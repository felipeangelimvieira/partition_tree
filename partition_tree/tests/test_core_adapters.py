"""Shared behavior of framework adapters and their fitted native estimators."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import partitiontree as pt
from partitiontree import skcausal, sklearn, skpro


@pytest.mark.parametrize("cls,core_type", [
    (sklearn.PartitionTreeRegressor, pt.PartitionTree),
    (sklearn.PartitionForestRegressor, pt.PartitionForest),
])
@pytest.mark.parametrize("outputs", [1, 2])
def test_sklearn_regression_matches_core(cls, core_type, outputs):
    X = pd.DataFrame({"distance": np.arange(32, dtype=float)})
    y = pd.DataFrame({"hours": np.tile([2., 3., 5., 7.], 8)})
    if outputs == 2:
        y["cost"] = 10. - y.hours
    model = cls(max_leaves=4, random_state=7, dtype_overrides=None).fit(X, y)
    assert isinstance(model.core_, core_type)
    assert model.core_.seed == 7
    expected_keys = set(model.get_params(deep=False)) - {"dtype_overrides", "random_state"}
    assert set(model.core_.get_params(deep=False)) == expected_keys | {"seed"}
    query = X.iloc[[4, 1, 4]]
    forecast = model.core_.predict(pt.PTFrame(query))
    expected = forecast.mean().select(list(y)).to_arrow().to_pandas().to_numpy()
    np.testing.assert_allclose(model.predict(query), expected.ravel() if outputs == 1 else expected)
    assert clone(model).get_params() == model.get_params()


def test_regression_refit_is_atomic():
    X = pd.DataFrame({"x": np.arange(32.)})
    model = sklearn.PartitionTreeRegressor().fit(X, X.x)
    fitted = model.core_
    expected = model.predict(X)
    with pytest.raises(ValueError, match="constant"):
        model.fit(X.rename(columns={"x": "other"}), np.ones(len(X)))
    assert model.core_ is fitted
    np.testing.assert_allclose(model.predict(X), expected)


def test_prediction_uses_fitted_feature_domains():
    X = pd.DataFrame({"count": np.arange(32.), "grid": np.arange(32.) / 2, "id": np.arange(32)})
    model = sklearn.PartitionTreeRegressor(dtype_overrides={
        "count": pt.Domain.integer(), "grid": pt.Domain.quantized_continuous(.5),
    }).fit(X, (X["count"] ** 2).rename("cost"))
    fields = model.core_.feature_schema_
    assert fields["count"].domain.kind == "integer"
    assert fields["grid"].resolution == .5
    assert fields["id"].domain.kind == "continuous"
    np.testing.assert_allclose(model.predict(X), model.predict(X.iloc[:, ::-1]))
    np.testing.assert_allclose(model.predict(X), model.predict(pt.PTFrame(X)))
    with pytest.raises(ValueError, match="incompatible"):
        model.predict(pt.PTFrame(X, schema={"grid": pt.Domain.continuous()}))


def test_prediction_result_keys_as_training_names():
    X = pd.DataFrame({"query_id": np.arange(24.), "_query_id": np.arange(24.) ** 2})
    y = pd.DataFrame({"draw": X.query_id + 1., "query_id": X.query_id - 1.})
    model = sklearn.PartitionTreeRegressor(random_state=7).fit(X, y)
    plain = sklearn.PartitionTreeRegressor(random_state=7).fit(
        X.set_axis(["a", "b"], axis=1), y.set_axis(["c", "d"], axis=1)
    )
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(X),
                               plain.predict(X.set_axis(["a", "b"], axis=1)))


def test_named_series_and_reserved_feature_in_marginals():
    X = pd.DataFrame({"query_id": np.arange(32.), "b": np.tile([0., 1.], 16)})
    model = sklearn.PartitionTreeRegressor(dtype_overrides={"b": pt.Domain.integer()})
    model.fit(X, X.query_id.rename("hours"))
    assert list(model.core_.target_schema_) == ["hours"]
    explicit = pt.PTFrame(X[["b"]], schema={"b": pt.Domain.continuous()})
    with pytest.raises(ValueError, match="incompatible"):
        model.predict_marginal(explicit, over=["query_id"], reference=X)
    with pytest.raises(ValueError, match="fitted feature"):
        model.predict_marginal(X[["b"]], over=["_query_id"])
    with pytest.raises(ValueError, match="fitted field"):
        model.predict_marginal(X[["query_id"]].rename(columns={"query_id": "_query_id"}), over=["b"])
    assert len(model.predict_marginal(X[["b"]], over=["query_id"]).means()[0]) == len(X)


@pytest.mark.parametrize("cls,expected,core_type", [
    (sklearn.PartitionTreeClassifier, [.25, .75], pt.PartitionTree),
    (sklearn.PartitionForestClassifier, [.5, .5], pt.PartitionForest),
])
def test_weighted_one_leaf_classifier(cls, expected, core_type):
    X = np.zeros((4, 1))
    y = np.array([2, 7, 7, 2])
    fitted = cls(max_leaves=1, random_state=7).fit(X, y, sample_weight=[1., 2., 4., 1.])
    assert isinstance(fitted.core_, core_type)
    np.testing.assert_array_equal(fitted.classes_, [2, 7])
    np.testing.assert_allclose(fitted.predict_proba(X[:1]), [expected])


def test_classifier_core_names_and_paired_leaves():
    X = pd.DataFrame({"query_id": np.tile([0., 1.], 16), "b": np.arange(32.)})
    y = pd.Series(np.where(X.query_id, "yes", "no"), name="decision")
    model = sklearn.PartitionTreeClassifier(random_state=7).fit(X, y)
    assert list(model.core_.target_schema_) == ["decision"]
    assert model.core_.target_schema_["decision"].domain.kind == "categorical"
    leaves = model.apply_x(X)
    for paired, reachable in zip(model.apply_xy(X, y), leaves, strict=True):
        assert len(paired) == 1
        assert paired[0] in reachable
    query = X[["b"]].iloc[[3, 0]]
    probs = model.predict_marginal(query, over=["query_id"], reference=X)
    np.testing.assert_allclose(probs, model.predict_proba(X.iloc[[3, 0]]))


@pytest.mark.parametrize("cls,core_type", [
    (skpro.PartitionTreeRegressor, pt.PartitionTree),
    (skpro.PartitionForestRegressor, pt.PartitionForest),
])
def test_skpro_fitted_core(cls, core_type, monkeypatch):
    X = pd.DataFrame({"x": np.arange(32.)})
    y = pd.DataFrame({"b": np.cos(X.x), "a": X.x ** 2})
    model = cls(max_leaves=4, random_state=42, dtype_overrides=None).fit(X, y)
    assert isinstance(model.core_, core_type)
    query = X.iloc[[6, 2, 6]]
    expected = model.predict(query)
    assert list(expected) == ["b", "a"]
    assert expected.index.equals(query.index)
    core_mean = model.core_.predict(pt.PTFrame(query)).mean()
    np.testing.assert_allclose(expected, core_mean.select(["b", "a"]).to_arrow().to_pandas())

    def unexpected_materialization(self):
        raise AssertionError("interval batches should be produced directly")

    monkeypatch.setattr(pt.Distribution, "materialize", unexpected_materialization)
    forecast = model.predict_proba(query)
    assert forecast.index.equals(query.index)
    assert list(forecast.columns) == ["b", "a"]
    with pytest.raises(ValueError, match="constant"):
        model.fit(X.rename(columns={"x": "z"}), pd.DataFrame({"other": np.ones(len(X))}))
    pd.testing.assert_frame_equal(model.predict(query), expected)
    model.fit(X.rename(columns={"x": "z"}), y)
    assert list(model.core_.feature_schema_) == ["z"]


@pytest.mark.parametrize("density,regressor", [
    (skcausal.PartitionTreeDensity, skpro.PartitionTreeRegressor),
    (skcausal.PartitionForestDensity, skpro.PartitionForestRegressor),
])
def test_treatment_uses_one_core(density, regressor):
    X = pd.DataFrame({"x": np.linspace(0., 1., 32)})
    t = pd.DataFrame({"dose": np.sin(5 * X.x)})
    group = pd.DataFrame({"group": pd.Categorical(np.where(X.x < .5, "low", "high"))})
    joint = pd.concat([group, t], axis=1)
    configured = regressor(random_state=3, max_leaves=4)
    model = density(estimator=configured).fit(X, t)
    assert model.core_ is model.estimator_.core_
    model.fit(X, joint)
    assert model.core_ is model.estimator_
    assert list(model.core_.target_schema_) == ["group", "dose"]
    assert model.predict_density(X, joint).shape == (len(X), 1)
    model.fit(X, t)
    assert model.core_ is model.estimator_.core_
    assert not configured.is_fitted
    categorical = density().fit(X, group)
    assert categorical.core_ is categorical.estimator_.classifier_.core_


def test_external_classifier_for_scalar_treatment():
    from sklearn.dummy import DummyClassifier

    X = pd.DataFrame({"x": np.arange(32.)})
    group = pd.DataFrame({"group": pd.Categorical(["a", "a", "a", "b"] * 8)})
    configured = DummyClassifier(strategy="prior")
    model = skcausal.PartitionTreeDensity(estimator=configured).fit(X, group)
    assert model.estimator_.classifier_ is not configured
    np.testing.assert_allclose(model.predict_density(X[:4], group[:4]).ravel(), [.75, .75, .75, .25])


def test_grid_probability_and_treatment_density():
    from partitiontree.core._operations import treatment_density

    X = pt.PTFrame({"x": np.zeros(40)})
    t = pt.PTFrame({"dose": np.tile(np.arange(5) * .25, 8)})
    core = pt.PartitionTree(max_leaves=1, boundaries_expansion_factor=0.).fit(
        X, t.quantize({"dose": .25})
    )
    probability = core.predict(X).density(t).to_arrow().column("density").to_numpy()
    np.testing.assert_allclose(probability, 1 / 5)
    np.testing.assert_allclose(treatment_density(core, X, t), (1 / 5) / .25)


def test_flow_mixed_fit_and_exact_holdout():
    X = pt.PTFrame({"x": np.linspace(0., 1., 48)})
    Y = pt.PTFrame({
        "time": pt.Interval([1., 2., 3.] * 16, [1., 2.5, 4.] * 16, closed="both")
    })
    vx = pt.PTFrame({"x": [.25, .75]})
    vy = pt.PTFrame({"time": [1.5, 3.5]})
    params = dict(n_rounds=2, n_members=1, random_state=7,
                  validation_criterion="nll", early_stopping_rounds=None)
    fitted = [
        cls(**params).fit(X, Y, X_val=vx, y_val=vy)
        for cls in [sklearn.FlowPartitionTreeRegressor, skpro.FlowPartitionTreeRegressor]
    ]
    for model in fitted:
        assert isinstance(model.core_, pt.FlowPartitionTree)
        assert model.core_.predict(vx).schema["time"].reference_measure == "lebesgue"
        assert model.core_.validation_fraction == 0.
        assert len(model.validation_losses_[0]) == 2
    np.testing.assert_allclose(fitted[0].validation_losses_, fitted[1].validation_losses_)
    np.testing.assert_allclose(fitted[0].predict(vx), fitted[1].predict(vx).to_numpy().ravel())
    density = skcausal.FlowPartitionTreeDensity(estimator=skpro.FlowPartitionTreeRegressor(**params))
    with pytest.raises(ValueError, match="treatment"):
        density.fit(X, Y)


@pytest.mark.parametrize("cls", [sklearn.FlowPartitionTreeRegressor, skpro.FlowPartitionTreeRegressor])
def test_flow_holdout_uses_public_frame_names(cls):
    X = pt.PTFrame({"query_id": np.linspace(0., 1., 48)})
    Y = pt.PTFrame({"draw": np.linspace(1., 2., 48)})
    model = cls(n_members=1, n_rounds=2)
    model.fit(X, Y, X_val=X, y_val=Y)
    fitted = model.core_
    with pytest.raises(ValueError, match="query_id"):
        model.fit(X, Y, X_val=X.rename("query_id", "_query_id"), y_val=Y)
    with pytest.raises(ValueError, match="draw"):
        model.fit(X, Y, X_val=X, y_val=Y.rename("draw", "_draw"))
    assert model.core_ is fitted


@pytest.mark.parametrize("cls,kwargs", [
    (skcausal.BalancingPartitionTreeDensity, {}),
    (skcausal.BalancingPartitionForestDensity, {"n_estimators": 2}),
])
@pytest.mark.parametrize("label", ["dose", "draw"])
def test_balancing_stabilized_ratio(cls, kwargs, label):
    X = pd.DataFrame({"x": np.zeros(40)})
    t = pd.DataFrame({label: np.tile(np.arange(5) * .25, 8)})
    model = cls(
        **kwargs, max_leaves=1, random_state=7, row_subsampling_per_tree_with_replacement=False,
        dtype_overrides={label: pt.Domain.quantized_continuous(.25)},
    ).fit(X, t)
    np.testing.assert_allclose(model.predict_density(X, t), 1.)
    forecast = model.predict_marginal(
        X.iloc[:5, :0], over=["x"], reference=X, reference_sample_weights=np.arange(1., 41.)
    )
    masses = forecast.probability_mass(values=t.iloc[:5])
    np.testing.assert_allclose(masses, .2)
    assert np.sum(masses) == pytest.approx(1.)
    assert forecast.quantile([.5] * 5).column_names == [label]
    assert list(model.predict_proba(X.iloc[:1])[0].mean()) == [label]


def _builtin_cases():
    for stem, core_type, options in [
        ("PartitionTree", pt.PartitionTree, {}),
        ("PartitionForest", pt.PartitionForest, {"n_estimators": 2}),
        ("FlowPartitionTree", pt.FlowPartitionTree, {"n_rounds": 2, "n_members": 1}),
    ]:
        options = dict(max_leaves=3, random_state=5, **options)
        regressor = getattr(skpro, stem + "Regressor")
        density = getattr(skcausal, stem + "Density")
        for module in (sklearn, skpro):
            yield getattr(module, stem + "Regressor")(**options), core_type, "numeric"
        yield density(estimator=regressor(**options)), core_type, "numeric"
        if core_type is pt.FlowPartitionTree:
            continue
        classifier = getattr(sklearn, stem + "Classifier")
        yield classifier(**options), core_type, "categorical"
        yield density(estimator=classifier(**options)), core_type, "categorical"
        yield density(estimator=regressor(**options)), core_type, "joint"
        balancing = getattr(skcausal, "Balancing" + stem + "Density")
        yield balancing(**options), getattr(pt, "Balancing" + stem), "numeric"


@pytest.mark.parametrize("adapter,expected,kind", list(_builtin_cases()))
def test_each_builtin_uses_one_fitted_core(monkeypatch, adapter, expected, kind):
    from partitiontree.core import BasePartitionEstimator

    calls = []
    fit_frames = BasePartitionEstimator._fit_frames

    def record_fit(model, *args, **kwargs):
        result = fit_frames(model, *args, **kwargs)
        calls.append(model)
        return result

    monkeypatch.setattr(BasePartitionEstimator, "_fit_frames", record_fit)
    X = pd.DataFrame({"x": np.linspace(0., 1., 48)})
    value = pd.DataFrame({"amount": np.sin(4 * X.x)})
    label = pd.Series(pd.Categorical(np.where(X.x < .5, "a", "b")), name="group")
    treatment = {"numeric": value, "categorical": label.to_frame(), "joint": value.assign(group=label)}[kind]
    parameter = "estimator__max_leaves" if hasattr(adapter, "estimator") else "max_leaves"
    configured = clone(adapter).set_params(**{parameter: 5})
    fitted = configured.fit(X, treatment)
    assert fitted.core_.max_leaves == 5
    assert len(calls) == 1
    assert calls[0] is fitted.core_
    assert isinstance(fitted.core_, expected)
    assert fitted.core_.is_fitted

    query = pt.PTFrame(X.iloc[[3, 7, 2]])
    forecast = fitted.core_.predict(query)
    before = forecast.sample(3, seed=7).to_arrow()
    with pytest.raises(ValueError):
        fitted.fit(X.iloc[:-1], treatment)
    assert fitted.core_ is calls[0]
    assert fitted.core_.predict(query).sample(3, seed=7).to_arrow().equals(before)
    restored = pickle.loads(pickle.dumps(fitted))
    assert restored.core_.predict(query).sample(3, seed=7).to_arrow().equals(before)
    fitted.fit(X, treatment.iloc[::-1].reset_index(drop=True))
    assert len(calls) == 2
    assert calls[1] is fitted.core_
    assert calls[0] is not fitted.core_
    assert forecast.sample(3, seed=7).to_arrow().equals(before)

def test_same_named_native_target_keeps_its_own_domain():
    X = pd.DataFrame({"value": np.arange(40)})
    y = pt.PTFrame({"value": np.tile(np.arange(5) * .25, 8)}).quantize({"value": .25})
    model = sklearn.PartitionTreeRegressor(dtype_overrides=None).fit(X, y)
    assert model.core_.feature_schema_["value"].resolution is None
    assert model.core_.target_schema_["value"].resolution == .25


@pytest.mark.parametrize("cls", [sklearn.PartitionTreeRegressor, sklearn.PartitionForestRegressor])
@pytest.mark.parametrize("target", ["draw", "query_id"])
@pytest.mark.parametrize("reference", [False, True])
def test_marginal_public_output_labels(cls, target, reference):
    X = pd.DataFrame({"x": np.arange(40.)})
    y = pd.DataFrame({target: np.arange(40.)})
    kwargs = {"n_estimators": 2} if cls is sklearn.PartitionForestRegressor else {}
    model = cls(max_leaves=2, **kwargs).fit(X, y)
    forecast = model.predict_marginal(X[:2], over=[], **({"reference": X} if reference else {}))
    assert forecast.quantile([.5, .5]).columns == [target]
    assert forecast.quantiles(.5).columns == [target]
    assert forecast.sample(1, seed=3).columns == [target]
    observed = pt.PTFrame(y[:2])
    assert len(forecast.density(y=observed)) == 2
    assert len(forecast.point_density(y=observed)) == 2
    assert len(forecast.cdf(y=observed)) == 2
    assert len(forecast.probability_mass(y=observed)) == 2
    assert len(forecast.probability([(target, ">=", 0.)])) == 2
    assert forecast.take([0]).select_outputs([target]).quantile([.5]).columns == [target]


@pytest.mark.parametrize("cls", [skpro.PartitionTreeRegressor, sklearn.PartitionTreeClassifier])
def test_leaf_public_partition_labels(cls):
    X = pd.DataFrame({"query_id": np.arange(40.)})
    y = pd.Series(np.arange(40) % 2, name="draw")
    model = cls(max_leaves=2).fit(X, y)
    for leaf in model.get_leaves_info():
        assert set(leaf["partitions"]) == {"query_id", pt.TARGET_PREFIX + "draw"}


@pytest.mark.parametrize("target", ["draw", "query_id"])
def test_flow_reference_public_output_labels(target):
    X = pd.DataFrame({"x": np.arange(40.)})
    y = pd.DataFrame({target: np.arange(40.)})
    model = sklearn.FlowPartitionTreeRegressor(n_rounds=2, n_members=1).fit(X, y)
    forecast = model.predict_marginal(X[:2], over=[], reference=X)
    assert forecast.quantile([.5, .5]).columns == [target]
    assert len(forecast.density(pt.PTFrame(y[:2]))) == 2
