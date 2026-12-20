import pytest
from skbase.lookup import all_objects
from skbase.testing.test_all_objects import TestAllObjects as _TestAllObjects

import partitiontree as pt
from partitiontree.core import BasePartitionEstimator


class TestPartitionObjects(_TestAllObjects):
    package_name = "partitiontree.core"
    object_type_filter = BasePartitionEstimator
    valid_tags = [
        "capability:target_domains", "capability:outcome_forms",
        "capability:multioutput", "capability:sample_weights",
        "capability:external_validation", "capability:unconditional",
        "capability:missing_features", "distribution:reference",
    ]


def test_discovery():
    classes = all_objects(
        package_name="partitiontree.core",
        object_types=BasePartitionEstimator,
        return_names=False,
    )
    assert set(classes) == {
        pt.PartitionTree, pt.PartitionForest, pt.BalancingPartitionTree,
        pt.BalancingPartitionForest, pt.FlowPartitionTree,
    }
    assert pt.all_estimators() == classes


def test_class_tags_match_rust(model):
    tags = type(model).get_class_tags()
    assert set(tags["capability:target_domains"]) == model.capabilities.target_domains
    assert set(tags["capability:outcome_forms"]) == {
        form.value for form in model.capabilities.outcomes
    }
    assert tags == model.get_tags()


def test_skbase_filter_and_schema_discovery():
    expected = {pt.PartitionTree, pt.PartitionForest}
    classes = all_objects(
        package_name="partitiontree.core",
        object_types=BasePartitionEstimator,
        filter_tags={
            "capability:target_domains": "categorical",
            "capability:sample_weights": True,
            "distribution:reference": "product",
        },
        return_names=False,
    )
    assert set(classes) == expected
    Y = pt.PTFrame({"temperature": [19., 20.], "weather": ["sun", "rain"]})
    assert set(pt.all_estimators(Y=Y, sample_weights=True, reference="product")) == expected
    assert pt.all_estimators(Y=Y, multioutput=False) == []
    assert set(pt.all_estimators(reference="empirical")) == {
        pt.BalancingPartitionTree, pt.BalancingPartitionForest,
    }


def test_target_domain_and_observation_filters(readings):
    _, Y, _ = readings
    all_models = pt.all_estimators()
    multi = set(all_models) - {pt.FlowPartitionTree}
    grid = Y.quantize("temperature", resolution=1.)
    assert pt.all_estimators(Y) == pt.all_estimators(grid) == all_models
    assert set(pt.all_estimators(pt.PTFrame({"count": [7, 12]}))) == multi
    assert set(pt.all_estimators(pt.PTFrame({"a": [1., 2.], "b": [2., 3.]}))) == multi
    assert set(pt.all_estimators(target_domains=["continuous", "categorical"])) == multi
    assert pt.all_estimators(outcome_forms=["point", "explicit_interval"]) == [pt.FlowPartitionTree]
    assert pt.all_estimators(pt.PTFrame({"y": pt.Interval([1.], [2.])})) == [pt.FlowPartitionTree]
    classes = pt.PTFrame.from_observations(
        "y", "class_set", [{"labels": ["a"], "weights": None}]
    )
    assert pt.all_estimators(classes) == []


def test_unsupported_scalar_schemas_have_no_candidates(readings):
    _, Y, _ = readings
    assert pt.all_estimators(pt.PTFrame({"payload": [b"a", b"b"]})) == []
    mixed = Y.with_field(
        "temperature", reference_measure="lebesgue_plus_zero_atom", atom_weight=0.5
    )
    assert pt.all_estimators(mixed) == []


def test_fit_capabilities(readings):
    X, Y, query = readings
    assert pt.all_estimators(external_validation=True) == [pt.FlowPartitionTree]
    assert pt.all_estimators(sample_weights=False) == [pt.FlowPartitionTree]
    assert set(pt.all_estimators(unconditional=True)) == {
        pt.PartitionTree, pt.PartitionForest, pt.FlowPartitionTree,
    }
    assert pt.all_estimators(missing_features=True) == pt.all_estimators()
    X = pt.PTFrame({"hour": [None, 9., 10., 11., 12., 13.] * 8})
    for cls in pt.all_estimators():
        model = cls(**cls.get_test_params())
        if model.get_tag("capability:sample_weights"):
            kwargs = {"sample_weights": [1., 2.] * 24}
        else:
            kwargs = {"X_val": X, "Y_val": Y}
        model.fit(X, Y, **kwargs)
        assert len(model.predict(X.take([0])).mean()) == 1
        if model.get_tag("capability:unconditional"):
            model.fit(X.select([]), Y)
            assert len(model.predict(query.select([])).mean()) == 2


def test_invalid_filters(readings):
    with pytest.raises(TypeError, match="PTFrame"):
        pt.all_estimators({"y": [1, 2]})
    with pytest.raises(ValueError, match="column"):
        pt.all_estimators(readings[1].select([]))
    with pytest.raises(TypeError, match="sample_weights"):
        pt.all_estimators(sample_weights="yes")
    with pytest.raises(ValueError, match="reference"):
        pt.all_estimators(reference="invalid")
    with pytest.raises(TypeError, match="target_domains"):
        pt.all_estimators(target_domains=[1])
    with pytest.raises(TypeError, match="outcome_forms"):
        pt.all_estimators(outcome_forms=True)
