import pyarrow as pa
import pytest

from pyo3_partition_tree import PTFrame, PyPartitionTree


def test_frame_fit_predict_and_restore_with_nullable_features():
    x = PTFrame.from_data({"x": [None, 0.0, 0.0, 2.0, 2.0, None]})
    y = PTFrame.from_data({"response": [0.0, 0.0, 0.0, 4.0, 4.0, 0.0]})
    tree = PyPartitionTree(max_leaves=3, seed=7)
    tree.fit(x, y)
    restored = PyPartitionTree.from_bytes(tree.to_bytes())
    prediction = restored.predict(x).to_arrow()
    assert prediction.schema.names == ["response"]
    assert prediction.num_rows == 6
    assert prediction.column("response")[1].as_py() == prediction.column("response")[2].as_py()
    query = PTFrame.from_data(pa.table({"x": [2.0, None, 0.0]}))
    assert restored.predict(query).to_arrow().column("response").to_pylist() == [
        prediction.column("response")[i].as_py() for i in [3, 0, 1]
    ]
    assert restored.apply_x(x) == tree.apply_x(x)
    with pytest.raises(ValueError, match="missing"):
        restored.predict(x.select([]))
