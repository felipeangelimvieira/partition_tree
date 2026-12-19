import pytest

import partitiontree as pt


def probabilities(dist, event):
    return dist.probability(event).to_arrow().column("probability").to_pylist()


def test_probability_uses_event_measure(model, readings):
    X, _, query = readings
    model.set_params(max_leaves=1)
    if isinstance(model, pt.FlowPartitionTree):
        model.set_params(validation_fraction=0., early_stopping_rounds=None)
    if isinstance(model, (pt.PartitionForest, pt.BalancingPartitionForest)):
        model.set_params(row_subsampling_per_tree_with_replacement=False)
    Y = pt.PTFrame({"hour": [20., 22.] * 24}).quantize("hour", resolution=2.)
    pred = model.fit(X, Y).predict(query)
    t = pt.field("hour")
    for d in (pred, pred.materialize()):
        assert probabilities(d, t == 20.3) == [0., 0.]
        assert probabilities(d, t == 20.) == pytest.approx([.5, .5])
        assert probabilities(d, (t >= 20.) & (t < 22.)) == pytest.approx([.5, .5])
        assert probabilities(d, (t >= 20.) & (t <= 22.)) == pytest.approx([1., 1.])
        assert probabilities(d, (t < 22.) & (t >= 22.)) == [0., 0.]


def test_continuous_interval(readings):
    X, _, query = readings
    Y = pt.PTFrame({"temperature": [0., 4.] * 24})
    settings = dict(max_leaves=1, boundaries_expansion_factor=0.)
    t = pt.field("temperature")
    for m in (pt.PartitionTree(**settings), pt.FlowPartitionTree(
            n_rounds=1, n_members=1, validation_fraction=0., early_stopping_rounds=None,
            **settings)):
        pred = m.fit(X, Y).predict(query)
        assert probabilities(pred, (t >= 1.) & (t < 3.)) == pytest.approx([.5, .5])
        assert probabilities(pred, t == 2.) == [0., 0.]
        with pytest.raises(ValueError):
            pred.probability(t > "cold")
        with pytest.raises(TypeError):
            bool(t > 2.)
        with pytest.raises(TypeError):
            0 < t < 2.


def test_joint_event_uses_shared_mass(readings):
    X, _, query = readings
    Y = pt.PTFrame({"n": [0, 1] * 24, "group": ["a", "b"] * 24})
    pred = pt.BalancingPartitionTree(max_leaves=1).fit(X, Y).predict(query)
    low = pt.field("n") < 1
    same = pt.field("group") == "a"
    assert probabilities(pred, low & same) == pytest.approx([.5, .5])
    swapped = pred.materialize().marginal(["group", "n"])
    assert probabilities(swapped, low & same) == pytest.approx([.5, .5])
    assert probabilities(swapped, low & (pt.field("group") == "b")) == [0., 0.]
    with pytest.raises(ValueError, match="group"):
        pred.marginal(["n"]).probability(same)
    with pytest.raises(ValueError, match="group"):
        pred.probability(pt.field("group") < "b")


def test_category_event_uses_the_fitted_label_type(readings):
    import pyarrow as pa

    X, _, query = readings
    for dtype, values in [(pa.float32(), [.1, .2]), (pa.float64(), [1e-8, 1e-7]),
                          (pa.int64(), [7, 12]), (pa.bool_(), [True, False])]:
        Y = pt.PTFrame(
            {"label": pa.array(values * 24, type=dtype)},
            schema={"label": pt.Domain.categorical()},
        )
        pred = pt.PartitionTree(max_leaves=1).fit(X, Y).predict(query)
        labels = pt.field("label")
        assert probabilities(pred, labels == values[0]) == [.5, .5]
        with pytest.raises(ValueError, match="label"):
            pred.probability(labels == str(values[0]))
