import pyarrow as pa
import pytest

import partitiontree as pt


def test_joint_samples_and_keys(readings):
    X, _, query = readings
    Y = pt.PTFrame({"a": [0, 1] * 24, "b": [0, 1] * 24})
    pred = pt.BalancingPartitionTree(max_leaves=1).fit(X, Y).predict(query)
    a = pred.sample(n=100, seed=7).to_arrow()
    assert a.equals(pred.materialize().sample(n=100, seed=7).to_arrow())
    assert a.column("query_id").to_pylist() == ["B"] * 100 + ["A"] * 100
    assert a.column("draw").to_pylist() == list(range(100)) * 2
    assert a.column("a").to_pylist() == a.column("b").to_pylist()
    assert set(a.column("a").to_pylist()) == {0, 1}
    assert pred.marginal(["b"]).sample(n=1).column_names == ["query_id", "draw", "b"]
    for n in (0, -1, True, 2.5, 2**64):
        with pytest.raises((TypeError, ValueError, OverflowError)):
            pred.sample(n)


def test_sample_grid_and_empty(model, readings):
    X, Y, query = readings
    model.fit(X, Y.quantize("temperature", resolution=1.))
    pred = model.predict(query)
    draws = pred.sample(n=10, seed=4)
    assert draws.shape == (20, 3)
    assert draws.schema["temperature"].observation == "point"
    assert all(float(v).is_integer() for v in draws.to_arrow().column(2).to_pylist())
    empty = model.predict(query.take([])).sample(n=10)
    assert empty.shape == (0, 3)
    assert empty.to_arrow().schema == draws.to_arrow().schema


@pytest.mark.parametrize("labels", [[True, False], [7, 12], ["a", "b"]])
def test_sample_categories_keep_identity(labels, readings):
    X, _, query = readings
    Y = pt.PTFrame({"label": labels * 24}, schema={"label": pt.Domain.categorical()})
    for cls in (pt.PartitionTree, pt.BalancingPartitionTree):
        dist = cls(max_leaves=1).fit(X, Y).predict(query)
        draws = dist.sample(n=50, seed=8)
        assert draws.schema["label"].domain.kind == "categorical"
        assert draws.to_arrow().column("label").type == pa.array(labels).type
        assert set(draws.to_arrow().column("label").to_pylist()) == set(labels)


def test_draws_reproducible_across_workers(readings):
    X, Y, query = readings
    def sample(jobs):
        forest = pt.PartitionForest(n_estimators=3, n_jobs=jobs, seed=7)
        return forest.fit(X, Y).predict(query).sample(20, seed=11).to_arrow()
    assert sample(1).equals(sample(2))
