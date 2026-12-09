import pytest

from pyo3_partition_tree import PTFrame, PyBalancingPartitionForest, PyBalancingPartitionTree


@pytest.mark.parametrize("cls", [PyBalancingPartitionTree, PyBalancingPartitionForest])
def test_native_balancing_distinguishes_null_from_unseen_treatments(cls):
    x = PTFrame.from_data({"x": [0.0] * 4})
    y = PTFrame.from_data({"t": ["yes", None, "yes", None]})
    weights = PTFrame.from_data({"w": [1.0, 3.0, 1.0, 3.0]})
    model = cls(max_leaves=1)
    model.fit(x, y, weights)
    query = PTFrame.from_data({"t": [None, "never-seen", "yes", None]})
    laws = model.predict_distribution(x)
    assert laws.probability_mass(query) == pytest.approx([0.75, 0.0, 0.25, 0.75])
    assert model.predict_density_ratio(x, query)[1] == 1.0
    assert model.predict_density(x, query)[1] == 0.0
    restored = cls.from_bytes(model.to_bytes())
    assert restored.predict_distribution(x).probability_mass(query) == pytest.approx(
        [0.75, 0.0, 0.25, 0.75]
    )
