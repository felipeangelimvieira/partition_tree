import pickle

import numpy as np
import pyarrow as pa
import pytest

import partitiontree as pt


def test_support_follows_field_through_arrow_and_schema_reuse():
    domain = pt.Domain.continuous(support=(-2, 5))
    frame = pt.PTFrame({"x": [1., 2.], "y": [2., 3.]}, schema={"y": domain})
    subset = frame.select(["y"]).take([1, 0])
    restored = pt.PTFrame(subset.to_arrow())
    field = pt.PTFrame({"y": [3.]}, schema=restored.schema).schema["y"]
    assert field.support == field.domain.support == (-2, 5)
    assert pickle.loads(pickle.dumps(domain)).support == (-2, 5)
    assert frame.schema["x"].support is None


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1), (0, np.inf), (np.nan, 1)])
def test_support_requires_finite_ordered_bounds(bounds):
    with pytest.raises(ValueError, match="support"):
        pt.Domain.continuous(support=bounds)


def test_arrow_support_requires_both_endpoints():
    field = pa.field("y", pa.float64(), metadata={"pt.support.lower": "0"})
    with pytest.raises(ValueError, match="support"):
        pt.PTFrame(pa.record_batch([[1.]], schema=pa.schema([field])))


@pytest.mark.parametrize("cls, options", [
    (pt.PartitionTree, {}),
    (pt.PartitionForest, {"n_estimators": 3, "row_subsampling_per_tree": .5}),
])
@pytest.mark.parametrize("expansion", [0., 1.])
def test_joint_density_uses_each_coordinates_support(cls, options, expansion):
    x = pt.PTFrame({"x": [1., 2.] * 12})
    y = pt.PTFrame({"a": [.4, .6] * 12, "b": [10., 20.] * 12, "c": [3.] * 24})
    y = y.with_field("a", support=(0, 1)).with_field("c", support=(0, 6))
    model = cls(max_leaves=1, seed=7, boundaries_expansion_factor=expansion, **options)
    fitted = pickle.loads(pickle.dumps(model.fit(x, y)))
    assert fitted.target_schema_["a"].support == (0, 1)
    obs = pt.PTFrame({"a": [.1, .9, 1.1], "b": [15.] * 3, "c": [1., 5., 3.]})
    density = fitted.predict(x.take([0, 1, 0])).density(obs).to_arrow()["density"]
    expected = 1 / (6 * 10 * (1 + expansion))
    assert density.to_pylist() == pytest.approx([expected, expected, 0.])


@pytest.mark.parametrize("interval", [False, True])
@pytest.mark.parametrize("refit", [False, True])
def test_affine_support_covers_unobserved_values_and_validation(interval, refit):
    x = pt.PTFrame({"x": [1., 2.] * 12})
    values = pt.Interval([.4] * 24, [.6] * 24) if interval else [.4, .6] * 12
    y = pt.PTFrame({"y": values}).with_field("y", support=(0., 1.))
    val = pt.PTFrame({"y": [.1, .9]})
    query = x.take([0, 1])
    model = pt.FlowPartitionTree(n_members=1, n_rounds=1, max_leaves=1,
                                 refit=refit, boundaries_expansion_factor=2., validation_criterion="nll")
    model.fit(x, y, X_val=query, Y_val=val)
    dist = pickle.loads(pickle.dumps(model)).predict(query)
    assert dist.density(val).to_arrow()["density"].to_pylist() == pytest.approx([1., 1.])
    with pytest.raises(ValueError, match="support"):
        model.fit(x, y, X_val=query, Y_val=val.with_field("y", support=(-1, 1)))
    with pytest.raises(ValueError, match="row 1"):
        model.fit(x, y, X_val=query, Y_val=pt.PTFrame({"y": [.2, 1.1]}))


@pytest.mark.parametrize("model", [pt.PartitionTree(), pt.PartitionForest(n_estimators=2),
                                    pt.FlowPartitionTree(n_rounds=1, n_members=1)])
def test_training_checks_support_before_sampling(model):
    x = pt.PTFrame({"x": [1., 2.] * 12})
    y = pt.PTFrame({"time": [0., 1.] * 11 + [.5, 1.1]}).with_field("time", support=(0, 1))
    with pytest.raises(ValueError, match="time.*row 23"):
        model.fit(x, y)


def test_flow_checks_interval_endpoints_and_base():
    x = pt.PTFrame({"x": [1., 2.] * 12})
    y = pt.PTFrame({"y": pt.Interval([0.] * 24, [1.] * 23 + [1.1])})
    with pytest.raises(ValueError, match="row 23"):
        pt.FlowPartitionTree(n_rounds=1).fit(x, y.with_field("y", support=(0, 1)))
    points = pt.PTFrame({"y": [0., 1.] * 12}).with_field("y", support=(0, 1))
    with pytest.raises(ValueError, match="affine"):
        pt.FlowPartitionTree(base_cdf="marginal").fit(x, points)
