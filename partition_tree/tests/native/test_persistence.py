import pickle

import pytest

import partitiontree as pt


def assert_schema(actual, expected):
    assert list(actual) == list(expected)
    for name, field in expected.items():
        other = actual[name]
        assert other.domain.kind == field.domain.kind
        assert other.dtype == field.dtype
        if hasattr(field, "observation"):
            assert other.observation == field.observation
        assert other.resolution == field.resolution
        assert other.reference_measure == field.reference_measure


def test_core_pickle_round_trip(model, readings):
    X, Y, query = readings
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert not restored.is_fitted
    assert restored.get_params() == model.get_params()
    model.fit(X, Y.quantize('temperature', resolution=1.))
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert restored.is_fitted
    assert not restored.clone().is_fitted
    assert_schema(restored.feature_schema_, model.feature_schema_)
    assert_schema(restored.target_schema_, model.target_schema_)
    before = model.predict(query)
    after = restored.predict(query)
    assert_schema(after.schema, before.schema)
    assert after.mean().to_arrow().equals(before.mean().to_arrow())
    assert after.sample(4, seed=7).to_arrow().equals(before.sample(4, seed=7).to_arrow())
    expected = after.mean().to_arrow()
    restored.fit(X, Y)
    assert after.mean().to_arrow().equals(expected)


@pytest.mark.parametrize("labels", [["cold", "warm"], [2, 9]])
def test_categorical_pickle(labels):
    model = pt.PartitionTree(**pt.PartitionTree.get_test_params())
    X = pt.PTFrame({"station": ["north", "south"] * 24, "hour": [8., 12.] * 24})
    Y = pt.PTFrame(
        {"label": labels * 24, "degrees": [20., 25.] * 24},
        schema={"label": pt.Domain.categorical()},
    )
    model.fit(X, Y)
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert_schema(restored.feature_schema_, model.feature_schema_)
    assert_schema(restored.target_schema_, model.target_schema_)
    before, after = model.predict(X), restored.predict(X)
    assert_schema(after.schema, before.schema)
    assert after.sample(4, seed=7).to_arrow().equals(before.sample(4, seed=7).to_arrow())


def test_flow_mixed_observations_pickle():
    X = pt.PTFrame({"x": [0., 1., 2.] * 16})
    Y = pt.PTFrame({"time": pt.Interval([1., 2., 3.] * 16,
                                        [1., 3., 4.] * 16, closed="both")})
    model = pt.FlowPartitionTree(**pt.FlowPartitionTree.get_test_params()).fit(X, Y)
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert_schema(restored.target_schema_, model.target_schema_)
    before, after = model.predict(X), restored.predict(X)
    assert_schema(after.schema, before.schema)
    assert after.mean().to_arrow().equals(before.mean().to_arrow())
    assert after.sample(4, seed=7).to_arrow().equals(before.sample(4, seed=7).to_arrow())
