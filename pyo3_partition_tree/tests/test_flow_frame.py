import pytest

from pyo3_partition_tree import PTFrame, PyFlowPartitionTree


def test_native_flow_uses_fitted_domains_for_validation_and_prediction():
    x = PTFrame.from_data({"group": ["A", "B"] * 8, "amount": list(range(16))})
    y = PTFrame.from_data({"cost": [float(i % 4) for i in range(16)]}).with_field(
        "cost", logical_dtype="quantized_continuous", resolution=1.0,
    )
    model = PyFlowPartitionTree(n_rounds=2, seed=7)
    model.fit(x, y, X_val=x, y_val=y)
    means = model.predict(x).to_arrow().column("cost").to_pylist()
    assert model.target_kind == "quantized_continuous"
    # Integrating member maps and integrating the mixture sum in different orders.
    assert means == pytest.approx(model.predict_distribution(x).mean(), abs=2e-15, rel=2e-15)
    assert model.predict(x.select(["amount", "group"])).to_arrow().column("cost").to_pylist() == means
    conflicting = y.with_field("cost", logical_dtype="continuous")
    with pytest.raises(ValueError, match="cost"):
        model.fit(x, y, X_val=x, y_val=conflicting)
