"""Verify that a clean install exposes the requested framework adapters."""

import sys
from importlib import import_module
from importlib.util import find_spec

from partition_tree import Domain
from pyo3_partition_tree import Domain as NativeDomain

assert Domain is NativeDomain

expected = {
    "base": set(),
    "sklearn": {"sklearn"},
    "skpro": {"sklearn", "skpro"},
    "skcausal": {"sklearn", "skpro", "skcausal"},
    "all": {"sklearn", "skpro", "skcausal"},
}[sys.argv[1]]

for framework in ("sklearn", "skpro", "skcausal"):
    assert (find_spec(framework) is not None) == (framework in expected), framework
    if framework in expected:
        import_module(f"partition_tree.{framework}")
