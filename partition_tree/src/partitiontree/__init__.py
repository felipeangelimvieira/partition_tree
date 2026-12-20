from pyo3_partition_tree import Domain, Interval, OutcomeForm, PTFrame, TARGET_PREFIX

from partitiontree.core import (
    BalancingPartitionForest,
    BalancingPartitionTree,
    FlowPartitionTree,
    PartitionForest,
    PartitionTree,
    all_estimators,
)
from partitiontree.distribution import Distribution
from partitiontree.events import field

TARGET_COLUMN = "target"

__all__ = [
    "OutcomeForm", "Domain", "Interval", "PTFrame", "TARGET_COLUMN", "TARGET_PREFIX",
    "PartitionTree", "PartitionForest", "BalancingPartitionTree",
    "BalancingPartitionForest", "FlowPartitionTree", "Distribution", "field", "all_estimators",
]


def _restore_estimator(version, adapter, metadata, artifact):
    """Reconstruct an estimator from its versioned Python adapter state."""
    from importlib import import_module
    import pyo3_partition_tree as native

    if version != 1:
        raise ValueError(f"Unsupported partition estimator adapter version {version}")
    adapters = {
        "sklearn.tree.classifier": ("sklearn", "PartitionTreeClassifier", "PyPartitionTree"),
        "sklearn.tree.regressor": ("sklearn", "PartitionTreeRegressor", "PyPartitionTree"),
        "sklearn.forest.classifier": ("sklearn", "PartitionForestClassifier", "PyPartitionForest"),
        "sklearn.forest.regressor": ("sklearn", "PartitionForestRegressor", "PyPartitionForest"),
        "skpro.tree.regressor": ("skpro", "PartitionTreeRegressor", "PyPartitionTree"),
        "skpro.forest.regressor": ("skpro", "PartitionForestRegressor", "PyPartitionForest"),
        "skcausal.balancing.forest.density": ("skcausal", "BalancingPartitionForestDensity", "PyBalancingPartitionForest"),
        "skcausal.balancing.tree.density": ("skcausal", "BalancingPartitionTreeDensity", "PyBalancingPartitionTree"),
        "sklearn.flow.regressor": ("sklearn", "FlowPartitionTreeRegressor", "PyFlowPartitionTree"),
        "skpro.flow.regressor": ("skpro", "FlowPartitionTreeRegressor", "PyFlowPartitionTree"),
    }
    if adapter not in adapters:
        raise ValueError(f"Unknown partition estimator adapter {adapter!r}")
    framework, name, backend = adapters[adapter]
    cls = getattr(import_module(f"partitiontree.{framework}"), name)
    obj = cls.__new__(cls)
    obj.__dict__.update(metadata)
    if artifact is not None:
        obj._set_native_backend(getattr(native, backend).from_bytes(artifact))
    return obj
