import subprocess
import sys


def test_native_import(tmp_path):
    subprocess.run(
        [sys.executable, "-c", """
import sys
import partitiontree as pt

assert pt.FlowPartitionTree().supports(pt.OutcomeForm.POINT)
assert not {"pandas", "sklearn", "skpro", "skcausal"}.intersection(sys.modules)
"""],
        cwd=tmp_path,
        check=True,
    )
