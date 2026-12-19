from skbase.lookup import all_objects
from skbase.testing.test_all_objects import TestAllObjects as _TestAllObjects

import partitiontree as pt
from partitiontree.core import BasePartitionEstimator


class TestPartitionObjects(_TestAllObjects):
    package_name = "partitiontree.core"
    object_type_filter = BasePartitionEstimator
    valid_tags = ["capability:multioutput"]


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
    for cls in classes:
        assert cls.get_class_tag("capability:multioutput") == (cls is not pt.FlowPartitionTree)
