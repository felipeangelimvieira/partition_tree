"""Cross-language artifact and pickle contracts for partition estimators."""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest

from partitiontree.sklearn import (
    PartitionForestClassifier,
    PartitionForestRegressor,
    PartitionTreeClassifier,
)
from pyo3_partition_tree import PyPartitionForest, PyPartitionTree


MAGIC = b"PTMODEL\0"
HEADER_LEN = 40


def _crc32c(data: bytes) -> int:
    """Compute CRC32C independently of the Rust artifact implementation."""
    value = 0xFFFFFFFF
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
    return (~value) & 0xFFFFFFFF


def _assert_production_metadata(
    state: bytes, metadata: dict[str, object], *, kind: str, kind_id: int
) -> None:
    assert state[:8] == MAGIC
    encoded_len = int.from_bytes(state[20:28], "little")
    decoded_len = int.from_bytes(state[28:36], "little")
    checksum = int.from_bytes(state[36:40], "little")
    assert metadata == {
        "container_version": 0,
        "model_kind": kind,
        "model_schema_version": 5,
        "encoding": "bincode1_fixint_little_endian",
        "compression": "zstd3",
        "profile": "production",
        "encoded_len": encoded_len,
        "decoded_len": decoded_len,
        "checksum": checksum,
    }
    assert int.from_bytes(state[8:10], "little") == 0
    assert int.from_bytes(state[10:12], "little") == kind_id
    assert int.from_bytes(state[12:16], "little") == 5
    assert state[16:20] == bytes((0, 1, 0, 0))
    assert len(state) == HEADER_LEN + encoded_len
    assert encoded_len < decoded_len
    assert checksum == _crc32c(state[HEADER_LEN:])


def _raw_regression_data() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    x = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    y = pl.DataFrame({"target": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]})
    query = pl.DataFrame({"x": [0.5, 2.5, 4.5]})
    return x, y, query


def _fitted_raw_partition_tree() -> tuple[PyPartitionTree, pl.DataFrame]:
    x, y, query = _raw_regression_data()
    model = PyPartitionTree(
        max_leaves=5,
        boundaries_expansion_factor=0.1,
        seed=7,
    )
    model.fit(x, y, None)
    return model, query


def _fitted_raw_partition_forest() -> tuple[PyPartitionForest, pl.DataFrame]:
    x, y, query = _raw_regression_data()
    model = PyPartitionForest(
        n_estimators=3,
        max_leaves=5,
        boundaries_expansion_factor=0.1,
        row_subsampling_per_tree=1.0,
        col_subsample_per_node=1.0,
        seed=11,
    )
    model.fit(x, y, None)
    return model, query


def test_raw_partition_tree_pickle_is_production_artifact() -> None:
    model, query = _fitted_raw_partition_tree()
    before = model.predict(query).to_arrow().to_pylist()
    fitted_nodes = model.get_nodes_info()
    fitted_history = model.get_split_history()
    fitted_leaves = model.get_leaves_info()

    state = model.__getstate__()
    assert type(state) is bytes
    assert state == model.to_bytes() == model.to_bytes()
    _assert_production_metadata(
        state,
        model.artifact_metadata(),
        kind="partition_tree",
        kind_id=0,
    )

    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert restored.predict(query).to_arrow().to_pylist() == before
    assert restored.__getstate__() == state
    assert restored.get_leaves_info() == fitted_leaves
    assert fitted_nodes
    assert fitted_history
    with pytest.raises(
        RuntimeError,
        match="^node information was not persisted in this production artifact$",
    ):
        restored.get_nodes_info()
    with pytest.raises(
        RuntimeError,
        match="^split history was not persisted in this production artifact$",
    ):
        restored.get_split_history()


def test_raw_partition_forest_pickle_is_production_artifact() -> None:
    model, query = _fitted_raw_partition_forest()
    before = model.predict(query).to_arrow().to_pylist()
    fitted_nodes = model.get_nodes_info()
    fitted_history = model.get_split_history()

    state = model.__getstate__()
    assert type(state) is bytes
    assert state == model.to_bytes() == model.to_bytes()
    _assert_production_metadata(
        state,
        model.artifact_metadata(),
        kind="partition_forest",
        kind_id=1,
    )

    restored = pickle.loads(pickle.dumps(model, protocol=5))
    assert restored.predict(query).to_arrow().to_pylist() == before
    assert restored.__getstate__() == state
    assert fitted_nodes
    assert fitted_history
    with pytest.raises(
        RuntimeError,
        match="^node information was not persisted in this production artifact$",
    ):
        restored.get_nodes_info()
    with pytest.raises(
        RuntimeError,
        match="^split history was not persisted in this production artifact$",
    ):
        restored.get_split_history()


def test_typed_loaders_report_corruption_and_wrong_kind() -> None:
    tree, query = _fitted_raw_partition_tree()
    forest, _ = _fitted_raw_partition_forest()
    tree_state = tree.to_bytes()
    forest_state = forest.to_bytes()

    restored = PyPartitionTree.from_bytes(tree_state)
    assert (
        restored.predict(query).to_arrow().to_pylist()
        == tree.predict(query).to_arrow().to_pylist()
    )
    assert restored.to_bytes() == tree_state

    corrupt = bytearray(tree_state)
    corrupt[-1] ^= 0x01
    with pytest.raises(ValueError, match="model artifact checksum mismatch"):
        PyPartitionTree.from_bytes(bytes(corrupt))
    pickle_receiver = PyPartitionTree()
    with pytest.raises(ValueError, match="model artifact checksum mismatch"):
        pickle_receiver.__setstate__(bytes(corrupt))
    with pytest.raises(
        ValueError,
        match="wrong model artifact kind: expected partition tree, found partition forest",
    ):
        PyPartitionTree.from_bytes(forest_state)
    with pytest.raises(
        ValueError,
        match="wrong model artifact kind: expected partition tree, found partition forest",
    ):
        pickle_receiver.__setstate__(forest_state)


@pytest.mark.parametrize(
    ("configured", "kind"),
    [
        (PyPartitionTree(max_leaves=3, seed=17), "partition_tree"),
        (
            PyPartitionForest(
                n_estimators=2,
                max_leaves=3,
                row_subsampling_per_tree=1.0,
                col_subsample_per_node=1.0,
                seed=17,
            ),
            "partition_forest",
        ),
    ],
)
def test_unfitted_artifact_load_retains_parameters_for_refit(
    configured, kind: str
) -> None:
    x, y, query = _raw_regression_data()
    loaded = type(configured).from_bytes(configured.to_bytes())

    configured.fit(x, y, None)
    loaded.fit(x, y, None)

    assert (
        loaded.predict(query).to_arrow().to_pylist()
        == configured.predict(query).to_arrow().to_pylist()
    )
    assert loaded.to_bytes() == configured.to_bytes()
    assert loaded.artifact_metadata()["model_kind"] == kind


def test_sklearn_classifier_pickle_round_trip_preserves_predictions() -> None:
    x = np.array([[0.0], [0.1], [1.0], [1.1], [2.0], [2.1]])
    y = np.array(["red", "red", "green", "green", "blue", "blue"])
    query = np.array([[0.05], [1.05], [2.05]])
    model = PartitionTreeClassifier(max_leaves=7, random_state=23).fit(x, y)

    restored = pickle.loads(pickle.dumps(model, protocol=5))

    np.testing.assert_array_equal(restored.predict(query), model.predict(query))
    np.testing.assert_array_equal(
        restored.predict_proba(query), model.predict_proba(query)
    )
    assert restored.core_.is_fitted
    assert restored.core_.get_params() == model.core_.get_params()


def test_sklearn_regressor_pickle_round_trip_preserves_predictions() -> None:
    x = np.arange(12, dtype=float).reshape(-1, 1)
    y = np.repeat([0.0, 1.0, 2.0], 4)
    query = np.array([[0.5], [5.5], [10.5]])
    model = PartitionForestRegressor(
        n_estimators=3,
        max_leaves=5,
        row_subsampling_per_tree=1.0,
        col_subsample_per_node=1.0,
        random_state=29,
    ).fit(x, y)

    restored = pickle.loads(pickle.dumps(model, protocol=5))

    np.testing.assert_array_equal(restored.predict(query), model.predict(query))
    assert restored.core_.is_fitted
    assert restored.core_.get_params() == model.core_.get_params()


@pytest.mark.parametrize("factory", [_fitted_raw_partition_tree, _fitted_raw_partition_forest])
def test_standalone_research_file_retains_split_history(factory, tmp_path):
    model, query = factory()
    path = tmp_path / "model.pt"
    model.save(path, profile="research")
    assert path.read_bytes() == model.to_bytes(profile="research")
    restored = type(model).load(path)
    assert restored.get_split_history() == model.get_split_history()
    np.testing.assert_array_equal(restored.predict(query).to_arrow().column(0).to_numpy(), model.predict(query).to_arrow().column(0).to_numpy())


@pytest.mark.parametrize("framework", ["sklearn", "skpro"])
def test_flow_pickle_rebuilds_quantized_diagnostics_from_native_artifact(framework):
    from importlib import import_module

    import pandas as pd
    from pyo3_partition_tree import Domain

    cls = import_module(f"partitiontree.{framework}").FlowPartitionTreeRegressor

    X = pd.DataFrame({"x": np.arange(16, dtype=float)})
    y = pd.DataFrame({"out": np.tile([0., 0.5, 1., 1.5], 4)})
    model = cls(
        n_rounds=2,
        max_leaves=4,
        base_cdf="affine",
        dtype_overrides={"out": Domain.quantized_continuous(0.5)},
        n_jobs=1,
    ).fit(X, y)
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    fitted_attributes = (
        "n_members_",
        "member_layer_counts_",
        "learning_rates_",
        "split_counts_",
        "validation_losses_",
        "target_kind_",
        "quantized_resolution_",
        "quantized_domain_indices_",
        "domain_",
    )
    for name in fitted_attributes:
        assert getattr(restored, name) == getattr(model, name)
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


@pytest.mark.parametrize(
    "name, options",
    [
        ("PyPartitionTree", {}),
        ("PyPartitionForest", {"n_estimators": 3}),
        ("PyBalancingPartitionTree", {}),
        ("PyBalancingPartitionForest", {"n_estimators": 3}),
        ("PyFlowPartitionTree", {"n_members": 1, "n_rounds": 2, "validation_fraction": None}),
    ],
)
def test_native_split_selection_round_trip(name, options):
    import pyo3_partition_tree as native

    cls = getattr(native, name)
    settings = dict(max_leaves=6, seed=29, n_jobs=1, **options)
    best = cls(**settings)
    assert best.split_selection == "max_gain"
    model = cls(split_selection="uniform", **settings)
    with pytest.raises(ValueError, match="split_selection"):
        model.split_selection = "unknown"
    assert model.split_selection == "uniform"
    with pytest.raises(ValueError, match="split_selection"):
        cls(split_selection="unknown")

    values = np.arange(60, dtype=float)
    x = pl.DataFrame({"x": values})
    y = pl.DataFrame({"target": np.sin(values / 9) + values / 30})
    best.fit(x, y, None)
    model.fit(x, y, None)
    expected = model.predict_density(x, y)
    assert not np.allclose(best.predict_density(x, y), expected)
    restored = cls.from_bytes(model.to_bytes())
    assert restored.split_selection == "uniform"
    np.testing.assert_array_equal(restored.predict_density(x, y), expected)
    restored.fit(x, y, None)
    np.testing.assert_array_equal(restored.predict_density(x, y), expected)

    restored.split_selection = "max_gain"
    np.testing.assert_array_equal(restored.predict_density(x, y), expected)
    restored.fit(x, y, None)
    np.testing.assert_array_equal(restored.predict_density(x, y), best.predict_density(x, y))


@pytest.mark.parametrize(
    "framework, name",
    [
        ("sklearn", "PartitionTreeClassifier"),
        ("sklearn", "PartitionForestClassifier"),
        ("sklearn", "PartitionTreeRegressor"),
        ("sklearn", "PartitionForestRegressor"),
        ("sklearn", "FlowPartitionTreeRegressor"),
        ("skpro", "PartitionTreeRegressor"),
        ("skpro", "PartitionForestRegressor"),
        ("skpro", "FlowPartitionTreeRegressor"),
        ("skcausal", "BalancingPartitionTreeDensity"),
        ("skcausal", "BalancingPartitionForestDensity"),
    ],
)
def test_adapter_split_selection_clone(framework, name):
    from importlib import import_module

    from sklearn.base import clone

    import pandas as pd

    cls = getattr(import_module(f"partitiontree.{framework}"), name)
    options = {"n_jobs": 1, "max_leaves": 4}
    if "Forest" in name:
        options["n_estimators"] = 2
    if "Flow" in name:
        options.update(n_rounds=2, n_members=1)
    estimator = cls(**options)
    assert estimator.get_params()["split_selection"] == "max_gain"
    estimator.set_params(split_selection="uniform")
    copied = clone(estimator)
    assert copied.get_params()["split_selection"] == "uniform"
    values = np.arange(32, dtype=float)
    x = pd.DataFrame({"x": values})
    if "Classifier" in name:
        y = values % 2
    else:
        y = pd.DataFrame({"target": np.sin(values / 9)})
    copied.fit(x, y)
    assert copied.core_.split_selection == "uniform"


@pytest.mark.parametrize(
    "model",
    [
        PartitionTreeClassifier(leaf_smoothing_lambda=1.0),
        PartitionForestClassifier(
            leaf_smoothing_lambda=1.0, n_estimators=2, row_subsampling_per_tree=None
        ),
    ],
)
def test_smoothed_class_probabilities_round_trip(model):
    x = np.zeros((4, 1))
    model.fit(x, np.array([0, 0, 0, 1]))
    # Each class spans half the outcome domain and gets one pseudo-count.
    for fitted in (model, pickle.loads(pickle.dumps(model))):
        np.testing.assert_allclose(fitted.predict_proba(x[:1]), [[4 / 6, 2 / 6]])
