import os
import subprocess
import sys

import pytest
import pyo3_partition_tree


@pytest.fixture(params=[
    "PyPartitionTree", "PyPartitionForest", "PyBalancingPartitionTree",
    "PyBalancingPartitionForest", "PyFlowPartitionTree",
])
def model(request):
    return getattr(pyo3_partition_tree, request.param)()


def test_save_replaces_checkpoint(model, tmp_path):
    path = tmp_path / "checkpoint.pt"
    model.save(path)
    if os.name == "posix":
        path.chmod(0o640)
    model.split_selection = "uniform"

    model.save(path)

    assert path.read_bytes() == model.to_bytes()
    assert type(model).load(path).split_selection == "uniform"
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o640
    assert list(tmp_path.iterdir()) == [path]


def test_failed_save_preserves_checkpoint(model, tmp_path):
    pytest.importorskip("resource")
    path = tmp_path / "checkpoint.pt"
    model.save(path)
    original = path.read_bytes()
    subprocess.run(
        [sys.executable, "-c", """
import resource
import signal
import sys
import pyo3_partition_tree

model = getattr(pyo3_partition_tree, sys.argv[2]).load(sys.argv[1])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
_, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
try:
    model.save(sys.argv[1])
except ValueError:
    pass
else:
    raise AssertionError("save must fail under the file-size limit")
""", str(path), type(model).__name__],
        check=True, capture_output=True, text=True,
    )

    assert path.read_bytes() == original
    assert type(model).load(path).to_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
