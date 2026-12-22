import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from partitiontree.sklearn import FlowPartitionTreeRegressor as SklearnFlow
from partitiontree.skpro import FlowPartitionTreeRegressor as SkproFlow

from pyo3_partition_tree import Domain


@pytest.mark.parametrize("cls", [SklearnFlow, SkproFlow])
@pytest.mark.parametrize("quantized", [False, True])
def test_external_monitor_scores_fixed_training_path(cls, quantized):
    X = pd.DataFrame({"x": np.tile([0.0, 1.0], 64)})
    X["category"] = pd.Categorical(np.where(X.x == 0, "left", "right"))
    rng = np.random.default_rng(7)
    y = pd.DataFrame({"y": (X.x * 3 + rng.normal(size=len(X))).round(1)})
    options = (
        {"dtype_overrides": {"y": Domain.quantized_continuous(0.1)}}
        if quantized
        else {}
    )
    params = dict(
        n_members=2,
        n_exhaustive_members=1,
        n_rounds=4,
        max_leaves=6,
        random_state=2,
        validation_fraction=0.0,
        early_stopping_rounds=None,
        base_cdf="affine",
        x_split_backend="histogram",
        validation_criterion="mae",
        **options,
    )
    base = cls(**params).fit(X, y)
    X_val = pd.DataFrame({"x": [100.0] * 8, "category": pd.Categorical(["external"] * 8)})
    a = cls(**params).fit(X, y, X_val=X_val, y_val=y.iloc[:8])
    extreme = y.y.max() if quantized else 1000.0
    b = cls(**params).fit(X, y, X_val=X_val, y_val=pd.DataFrame({"y": [extreme] * 8}))
    assert a.member_layer_counts_ == b.member_layer_counts_ == [4, 4]
    assert all(len(scores) == 4 for scores in a.validation_losses_)
    assert not np.array_equal(a.validation_losses_, b.validation_losses_)
    expected = base.predict_log_prob(X, y.y.to_numpy())
    for monitored in [a, b]:
        np.testing.assert_array_equal(
            monitored.predict_log_prob(X, y.y.to_numpy()), expected
        )


def test_implicit_fraction_and_earliest_best_prefix():
    X = pd.DataFrame({"x": np.arange(100.0)})
    y = pd.DataFrame({"y": np.arange(100.0)})
    params = dict(
        n_members=1,
        n_rounds=5,
        max_depth=0,
        max_leaves=1,
        random_state=7,
        early_stopping_rounds=2,
        validation_criterion="nll",
    )
    model = SklearnFlow(**params).fit(X, y)
    explicit = SklearnFlow(validation_fraction=0.2, **params).fit(X, y)
    assert model.member_layer_counts_ == explicit.member_layer_counts_ == [1]
    np.testing.assert_array_equal(model.validation_losses_, [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(model.validation_losses_, explicit.validation_losses_)
    with pytest.raises(ValueError, match="validation"):
        SklearnFlow(validation_fraction=0, **params).fit(X, y)
    model = SklearnFlow(validation_fraction=0.2, **params).fit_with_validation(X, y, X, y)
    assert model.validation_fraction == 0.2


@pytest.mark.parametrize("criterion", ["nll", "mae", "crps"])
@pytest.mark.parametrize("quantized", [False, True])
def test_external_history_matches_attempted_prefix_predictions(criterion, quantized):
    X = pd.DataFrame({"x": np.tile([0.0, 1.0], 64)})
    y = pd.DataFrame(
        {"y": (3 * X.x + np.random.default_rng(7).normal(size=len(X))).round(1)}
    )
    q = X.iloc[:16]
    target = y.y.iloc[1:17].to_numpy()
    params = dict(
        n_members=1,
        learning_rate=0.5,
        max_leaves=8,
        random_state=4,
        validation_criterion=criterion,
        base_cdf="affine",
        boundaries_expansion_factor=0.0,
        dtype_overrides={"y": Domain.quantized_continuous(0.1)} if quantized else None,
    )
    stopped = SklearnFlow(n_rounds=8, early_stopping_rounds=2, **params).fit(
        X, y, X_val=q, y_val=target
    )
    assert stopped.member_layer_counts_ == [1]
    observed = []
    for rounds in (1, 2, 3):
        model = SklearnFlow(n_rounds=rounds, validation_fraction=0.0, early_stopping_rounds=None, **params).fit(X, y)
        if rounds == 1:
            np.testing.assert_array_equal(
                model.predict_cdf(q, target), stopped.predict_cdf(q, target)
            )
        if criterion == "nll":
            log_prob = model.predict_log_prob(q, target)
            if not quantized:
                log_prob += np.log(y.y.max() - y.y.min())
            score = -log_prob.mean()
        elif criterion == "mae":
            score = abs(target - model.predict_quantiles(q, [0.5])[:, 0]).mean()
        else:
            levels = (np.arange(10) + 0.5) / 10
            residual = target[:, None] - model.predict_quantiles(q, levels)
            score = 2 * np.maximum(levels * residual, (levels - 1) * residual).mean()
        observed.append(score)
    np.testing.assert_allclose(
        stopped.validation_losses_[0], observed, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("cls", [SklearnFlow, SkproFlow])
def test_invalid_external_validation_preserves_fitted_model(cls):
    X = pd.DataFrame({"x": np.arange(100.0)})
    y = pd.DataFrame({"y": np.arange(100.0)})
    model = cls(
        n_members=1, n_rounds=2, base_cdf="affine", validation_criterion="nll", random_state=7
    ).fit(X, y)
    before = model.predict(X)
    for vx, vy in [
        (None, y),
        (X, None),
        (X.iloc[:0], y.iloc[:0]),
        (X, y[:9]),
        (X.rename(columns={"x": "unknown"}), y),
        (X, y + 1000),
    ]:
        with pytest.raises(ValueError):
            model.fit(X, y, X_val=vx, y_val=vy)
        np.testing.assert_array_equal(before, model.predict(X))


@pytest.mark.parametrize("cls", [SklearnFlow, SkproFlow])
def test_random_pairs_wrapper_clone_fit_and_pickle(cls):
    X = pd.DataFrame({"x": np.arange(32.0)})
    y = pd.DataFrame({"target": np.sin(X.x)})
    options = dict(n_exhaustive_members=0, member_pair_budget=4)
    model = cls(n_rounds=2, n_members=3, random_state=23, **options)
    fitted = clone(model).fit(X, y)
    restored = pickle.loads(pickle.dumps(fitted))
    for candidate in (fitted, restored):
        for name, value in options.items():
            assert candidate.get_params()[name] == value
    np.testing.assert_array_equal(restored.predict(X), fitted.predict(X))


@pytest.mark.parametrize("cls", [SklearnFlow, SkproFlow])
def test_refit_combines_external_rows_after_selection(cls):
    x = pd.DataFrame({"x": np.arange(80.)})
    y = pd.DataFrame({"y": np.sin(x.x)})
    config = dict(n_members=2, n_rounds=5, max_leaves=1, random_state=42,
                  validation_criterion="mae", early_stopping_rounds=2,
                  learning_rate={"kind": "cosine", "initial": .4, "final": .1})
    holdout = dict(X_val=x[60:], y_val=y[60:] + 10.)
    selection = cls(**config).fit(x[:60], y[:60], **holdout)
    fitted = clone(cls(refit=True, **config)).fit(x[:60], y[:60], **holdout)
    full_y = pd.concat([y[:60], holdout["y_val"]])
    restored = pickle.loads(pickle.dumps(fitted))
    assert restored.refit
    assert restored.member_layer_counts_ == [1, 1]
    np.testing.assert_array_equal(restored.validation_losses_, selection.validation_losses_)
    np.testing.assert_allclose(restored.predict(x), (full_y.y.min() + full_y.y.max()) / 2)


def test_refit_requires_model_selection():
    x = pd.DataFrame({"x": np.arange(16.)})
    y = pd.DataFrame({"y": np.arange(16.)})
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        SklearnFlow(refit=True, early_stopping_rounds=None).fit(x, y)
