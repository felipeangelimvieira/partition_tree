import numpy as np
import pytest

import partitiontree as pt


def test_projection_preserves_output_order(readings):
    X, _, query = readings
    Y = pt.PTFrame({"a": [0., 4.] * 24, "b": [10., 14.] * 24})
    tree = pt.PartitionTree(max_leaves=1, boundaries_expansion_factor=0.)
    pred = tree.fit(X, Y).predict(query)
    view = pred.marginal(["b", "a"])
    assert list(pred.schema) == ["a", "b"]
    assert list(view.schema) == ["b", "a"]
    assert not view.is_materialized
    assert view.mean().column_names == ["query_id", "b", "a"]
    assert view.quantile(.25).to_arrow().to_pydict() == {
        "query_id": ["B", "A"], "b": [11., 11.], "a": [1., 1.]
    }
    a = view.marginal(["a"]).materialize()
    b = pred.materialize().marginal(["a"])
    assert a.is_materialized and b.is_materialized
    for p in (0., .25, 1.):
        assert a.quantile(p).to_arrow().equals(b.quantile(p).to_arrow())
        np.testing.assert_allclose(a.quantile(p).to_arrow().column(1), 4*p)
    for names in ([], ["b"], ["a", "a"], "a"):
        with pytest.raises((TypeError, ValueError)):
            a.marginal(names)
    for p in (-1, 1.01, float("nan"), float("inf"), True, [.5]):
        with pytest.raises((TypeError, ValueError)):
            a.quantile(p)


def test_marginal_numeric_with_labels(readings):
    X, _, query = readings
    Y = pt.PTFrame({"label": ["hi", "lo"] * 24, "n": [1, 3] * 24})
    for cls in (pt.PartitionTree, pt.BalancingPartitionTree):
        pred = cls(max_leaves=1).fit(X, Y).predict(query)
        for dist in (pred, pred.materialize()):
            with pytest.raises(ValueError, match="label"):
                dist.quantile(.5)
            numbers = dist.marginal(["n"])
            assert numbers.mean().to_arrow().column("n").to_pylist() == [2., 2.]
            q = numbers.quantile(.25)
            assert q.schema["n"].domain.kind == "integer"
            assert q.to_arrow().column("n").to_pylist() == [1, 1]


def test_quantized_quantile(model, readings):
    X, Y, query = readings
    pred = model.fit(X, Y.quantize("temperature", resolution=1.)).predict(query)
    for p in (0., .5, 1.):
        q = pred.quantile(p)
        assert q.schema["temperature"].observation == "point"
        assert q.to_arrow().equals(pred.materialize().quantile(p).to_arrow())
        assert all(float(v).is_integer() for v in q.to_arrow().column(1).to_pylist())
