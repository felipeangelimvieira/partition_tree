import pyarrow as pa
import pytest

import partitiontree as pt


def test_keyed_density_aligns_to_query(readings):
    X, _, query = readings
    Y = pt.PTFrame({"y": [0., 4.] * 24})
    model = pt.PartitionTree(max_leaves=1, boundaries_expansion_factor=0.).fit(X, Y)
    ids = pa.array(["B", "A"]).dictionary_encode()
    keys = pt.PTFrame({"query_id": ids, "hour": [8., 9.]})
    pred = model.predict(keys)
    obs = pt.PTFrame({"query_id": ["A", "B"], "y": [5., 2.]})
    for dist in (pred, pred.materialize()):
        scores = dist.density(obs).to_arrow()
        assert scores.column("query_id").equals(ids)
        assert scores.column("density").to_pylist() == [.25, 0.]
        assert dist.density(obs.select(["y"])).to_arrow().column(1).to_pylist() == [0., .25]
    assert model.predict(query.select(["hour"])).density(obs).to_arrow().column(1).to_pylist() == [0., .25]
    for invalid in [
        {"query_id": ["B", "C"], "y": [1., 2.]},
        {"query_id": ["B", "B"], "y": [1., 2.]},
        {"y": [2.]}, {"wrong": [1., 2.]}, {"y": [None, 2.]},
        {"y": [2., float("nan")]}, {"y": pt.Interval([1., 2.], [2., 3.])},
    ]:
        with pytest.raises(ValueError):
            pred.density(pt.PTFrame(invalid))


def test_grid_density_is_recorded_mass(model, readings):
    X, _, query = readings
    Y = pt.PTFrame({"temperature": [20., 22.] * 24}).quantize("temperature", resolution=2.)
    model.set_params(max_leaves=1)
    if isinstance(model, pt.FlowPartitionTree):
        model.set_params(validation_fraction=0., early_stopping_rounds=None)
    if isinstance(model, (pt.PartitionForest, pt.BalancingPartitionForest)):
        model.set_params(row_subsampling_per_tree_with_replacement=False)
    pred = model.fit(X, Y).predict(query)
    obs = pt.PTFrame({"temperature": [20., 20.3]})
    for dist in (pred, pred.materialize()):
        values = dist.density(obs).to_arrow().column(1).to_pylist()
        assert values == pytest.approx([.5, 0.])


def test_empirical_mass_and_projected_density(readings):
    X, _, query = readings
    Y = pt.PTFrame({"a": [1., 2., 2., 2.] * 12, "b": ["red", "blue", "blue", "blue"] * 12})
    pred = pt.BalancingPartitionTree(max_leaves=1).fit(X, Y).predict(query)
    assert pred.schema["a"].reference_measure == "counting"
    scores = pred.density(pt.PTFrame({"b": ["red", "red"], "a": [1., 2.]}))
    assert scores.to_arrow().column(1).to_pylist() == pytest.approx([.25, 0.])
    selected = pred.materialize().marginal(["a"])
    assert selected.density(Y.select(["a"]).take([0, 1])).to_arrow().column(1).to_pylist() == pytest.approx([.25, .75])
