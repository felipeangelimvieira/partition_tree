import numpy as np
import pytest


@pytest.mark.parametrize(
    ("model_name", "options"),
    [
        ("PyPartitionTree", {}),
        ("PyPartitionForest", {"n_estimators": 4}),
        ("PyBalancingPartitionTree", {}),
        ("PyBalancingPartitionForest", {"n_estimators": 4}),
        ("PyFlowPartitionTree", {"n_rounds": 3, "n_members": 2}),
    ],
)
def test_worker_count_preserves_paired_and_batch_laws(model_name, options):
    import polars as pl
    import pyo3_partition_tree as native

    rng = np.random.default_rng(13)
    x = pl.DataFrame(rng.normal(size=(160, 10)), schema=[f"x{i}" for i in range(10)])
    y = pl.DataFrame({"y": x["x0"] * x["x9"]})
    outputs = []
    for workers in (1, 4):
        model = getattr(native, model_name)(
            n_jobs=workers, max_leaves=6, seed=15, **options
        )
        model.fit(x, y, None)
        law = model.predict_distribution(x)
        paired = model.predict_density(x, y)
        np.testing.assert_allclose(paired, law.density(y), rtol=1e-11, atol=1e-13)
        outputs.append(paired)
    np.testing.assert_array_equal(*outputs)
