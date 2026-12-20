import gc
import weakref

import numpy as np
import pyarrow as pa
import pytest
from skbase._exceptions import NotFittedError

import partitiontree as pt


def test_fit_lifecycle(model, readings):
    X, Y, query = readings
    with pytest.raises(NotFittedError):
        model.predict(query)
    assert model.supports(pt.OutcomeForm.POINT)
    assert model.supports(pt.OutcomeForm.QUANTIZED_INTERVAL)
    assert model.fit(X, Y) is model
    assert model.get_fitted_params()["target_schema"] == Y.schema
    assert model.feature_schema_ == X.schema
    assert not model.clone().is_fitted
    old = model.predict(query)
    reference = model.predict(query).mean().to_arrow()
    Yi = pt.PTFrame({"temperature": pt.Interval([19.] * len(X), [float("inf")] * len(X))})
    reason = "non-finite endpoint" if isinstance(model, pt.FlowPartitionTree) else "explicit interval"
    with pytest.raises(ValueError, match=f"temperature.*{reason}"):
        model.fit(X, Yi)
    assert model.predict(query).mean().to_arrow().equals(reference)
    model.fit(X, pt.PTFrame({"temperature": [150., 160.] * 24}))
    new = model.predict(query)
    model.set_params(seed=5)
    assert not model.is_fitted
    assert old.mean().to_arrow().equals(reference)
    assert min(new.mean().to_arrow().column(1).to_pylist()) > 100.


def test_materialized_batch(model, readings):
    X, Y, query = readings
    model.fit(X, Y.quantize("temperature", resolution=1.))
    pred = model.predict(query)
    assert isinstance(pred, pt.Distribution)
    assert pred.schema["temperature"].reference_measure == "counting"
    assert pred.schema["temperature"].resolution == 1.
    expected = pred.mean().to_arrow()
    saved = pred.materialize()
    assert not pred.is_materialized
    assert saved.is_materialized and saved.materialize() is saved
    assert saved.schema == pred.schema
    assert expected.column_names == ["query_id", "temperature"]
    assert expected.column(0).to_pylist() == ["B", "A"]
    np.testing.assert_allclose(expected.column(1), saved.mean().to_arrow().column(1))
    assert model.predict(query.take([1])).mean().to_arrow().column(0).to_pylist() == ["A"]
    assert model.predict(query.take([])).materialize().mean().shape == (0, 2)


def test_predict_is_lazy_and_materialization_owns_results(readings, monkeypatch):
    X, Y, query = readings
    calls = []

    class Backend:
        def __init__(self, **params):
            self.native = native(**params)

        def __getattr__(self, name):
            return getattr(self.native, name)

        def predict_distribution(self, features):
            calls.append(len(features))
            return self.native.predict_distribution(features)

        def predict(self, features):
            calls.append(len(features))
            return self.native.predict(features)

    native = pt.PartitionTree._native_estimator
    Backend._validate_outcomes = staticmethod(native._validate_outcomes)
    monkeypatch.setattr(pt.PartitionTree, "_native_estimator", Backend)
    estimator = pt.PartitionTree(max_leaves=1).fit(X, Y)
    ref = weakref.ref(estimator._snapshot.backend)
    lazy = estimator.predict(query)
    assert repr(lazy) and lazy.schema["temperature"].reference_measure == "lebesgue"
    assert calls == []
    saved = lazy.materialize()
    del lazy, estimator, query
    gc.collect()
    assert ref() is None
    assert saved.mean().to_arrow().equals(saved.mean().to_arrow())
    assert calls == [2]


def test_query_contract(readings):
    X, Y, query = readings
    m = pt.PartitionTree().fit(X, Y)
    with pytest.raises(TypeError, match="PTFrame"):
        m.predict({"hour": [1.]})
    for bad in [
        {"query_id": ["a", "a"], "hour": [8., 9.]},
        {"query_id": [None, "a"], "hour": [8., 9.]},
        {"hour": [1.], "extra": [1.]}, {"minute": [9.]}, {"hour": ["night"]},
    ]:
        with pytest.raises(ValueError):
            m.predict(pt.PTFrame(bad))
    out = m.predict(X.take([1, 0])).mean().to_arrow()
    assert out.column(0).to_pylist() == [0, 1]
    keys = pa.array([7, 8], type=pa.uint16())
    pred = m.predict(pt.PTFrame({"query_id": keys, "hour": [8., 9.]}))
    assert pred.mean().to_arrow().column(0).equals(keys)
    with pytest.raises(ValueError, match="query_id"):
        m.fit(X.rename("hour", "query_id"), Y)


def test_multiple_means(model, readings):
    X, Y, query = readings
    joint = pt.PTFrame({"hour": [1., 2.] * 24, "y": [11., 12.] * 24})
    if not model.get_tag("capability:multioutput"):
        with pytest.raises(ValueError, match="one target"):
            model.fit(X, joint)
        return
    model.set_params(max_leaves=1)
    pred = model.fit(X, joint).predict(query)
    result = pred.materialize().mean().to_arrow()
    assert result.column_names == ["query_id", "hour", "y"]
    np.testing.assert_allclose(result.column(2), np.array(result.column(1)) + 10.)
    np.testing.assert_allclose(result.column(1), pred.mean().to_arrow().column(1))


def test_flow_validation_pair(readings):
    X, Y, query = readings
    model = pt.FlowPartitionTree(n_rounds=2, n_members=1, seed=42)
    with pytest.raises(ValueError, match="X_val.*Y_val"):
        model.fit(X, Y, X_val=X)
    model.fit(X, Y, X_val=X, Y_val=Y)
    assert model.validation_fraction == 0.15
    assert model.predict(query).mean().shape == (2, 2)


def test_fit_validates_public_names(readings):
    X, Y, _ = readings
    reserved = pt.TARGET_PREFIX + "temperature"
    with pytest.raises(ValueError, match="reserved"):
        pt.PartitionTree().fit(X, Y.rename("temperature", reserved))
