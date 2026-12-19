import pytest

import partitiontree as pt


@pytest.fixture
def readings():
    X = pt.PTFrame({"hour": [8., 9., 10., 11., 12., 13.] * 8})
    Y = pt.PTFrame({"temperature": [19.8, 20.3, 21.2, 21.7, 22.1, 23.] * 8})
    query = pt.PTFrame({"query_id": ["B", "A"], "hour": [9., 12.]})
    return X, Y, query


@pytest.fixture(params=[
    "PartitionTree", "PartitionForest", "BalancingPartitionTree",
    "BalancingPartitionForest", "FlowPartitionTree",
])
def model(request):
    cls = getattr(pt, request.param)
    return cls(**cls.get_test_params())
