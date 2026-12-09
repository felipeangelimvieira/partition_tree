import pickle

import numpy as np
import polars as pl
import pytest

from pyo3_partition_tree import (
    Domain,
    PTFrame,
    PyFlowPartitionTree,
    PyQuantizedDistributionBatch,
)


def fitted_quantized_flow():
    model = PyFlowPartitionTree(
        n_rounds=2,
        n_members=1,
        seed=13,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    )
    x = pl.DataFrame({"x": np.arange(12, dtype=float)})
    y = pl.DataFrame({"y": np.resize([-0.5, 0.0, 0.5], 12)})
    model.fit(x, y)
    return model, x


def collapsed_validation_tail_data():
    outcomes = [
        0.0,
        -100.0,
        1.0,
        -100.0,
        0.0,
        1.0,
        -100.0,
        1.0,
        -100.0,
        1.0,
        0.0,
        -100.0,
        1.0,
        0.0,
        -100.0,
        0.0,
        1.0,
        -100.0,
        -100.0,
        0.0,
    ]
    return pl.DataFrame({"x": np.arange(20, dtype=float)}), pl.DataFrame(
        {"y": outcomes}
    )


def test_pyo3_quantized_metadata_and_sparse_distribution():
    model, x = fitted_quantized_flow()
    assert model.target_kind == "quantized_continuous"
    assert model.quantized_resolution == 0.5
    assert model.quantized_domain_indices == (-1, 1)
    assert all(type(endpoint) is int for endpoint in model.quantized_domain_indices)
    assert model.quantized_domain == (-0.75, 0.75)
    dist = model.predict_proba(x.head(1))[0]
    assert sum(
        (hi - lo + 1) * mass for lo, hi, mass in dist.quantized_mass_segments()
    ) == pytest.approx(1.0)


def test_pyo3_quantized_packed_batch_matches_row_api():
    model, x = fitted_quantized_flow()
    query = x.head(3)
    rows = model.predict_proba(query)
    batch = model.predict_quantized_proba_packed(query)

    assert type(batch) is PyQuantizedDistributionBatch
    assert batch.n_rows == 3
    assert batch.resolution == 0.5
    assert batch.domain_indices == (-1, 1)
    assert batch.row_offsets.dtype == np.uintp
    assert batch.low_indices.dtype == np.int64
    assert batch.high_indices.dtype == np.int64
    assert batch.atom_masses.dtype == np.float64
    assert batch.row_offsets.tolist()[0] == 0
    assert batch.row_offsets.tolist()[-1] == len(batch.low_indices)
    assert not batch.row_offsets.flags.writeable
    assert not batch.atom_masses.flags.writeable
    assert batch.nbytes == sum(
        array.nbytes
        for array in (
            batch.row_offsets,
            batch.low_indices,
            batch.high_indices,
            batch.atom_masses,
        )
    )

    outcomes = np.asarray([-0.5, 0.0, 0.5])
    probabilities = np.asarray([0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        batch.quantized_mass(outcomes),
        [row.quantized_mass(value) for row, value in zip(rows, outcomes)],
    )
    np.testing.assert_allclose(
        batch.quantized_cdf(outcomes),
        [row.quantized_cdf(value) for row, value in zip(rows, outcomes)],
    )
    np.testing.assert_allclose(
        batch.quantized_pdf(outcomes),
        [row.quantized_pdf(value) for row, value in zip(rows, outcomes)],
    )
    np.testing.assert_allclose(
        batch.quantized_quantile(probabilities),
        [row.quantized_quantile(value) for row, value in zip(rows, probabilities)],
    )


def test_pyo3_packed_batch_arrays_cannot_be_made_writeable():
    model, x = fitted_quantized_flow()
    batch = model.predict_quantized_proba_packed(x.head(1))

    for name in ("row_offsets", "low_indices", "high_indices", "atom_masses"):
        array = getattr(batch, name)
        assert array is getattr(batch, name)
        assert not array.flags.owndata
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="cannot set WRITEABLE flag"):
            array.setflags(write=True)
        assert not array.flags.writeable


def test_pyo3_packed_batch_checks_arrays_and_take_positions():
    offsets = np.asarray([0, 3, 6], dtype=np.uintp)
    low = np.asarray([-1, 0, 1] * 2, dtype=np.int64)
    high = np.asarray([-1, 0, 1] * 2, dtype=np.int64)
    masses = np.asarray([0.2, 0.3, 0.5, 0.5, 0.3, 0.2], dtype=np.float64)
    batch = PyQuantizedDistributionBatch.from_arrays(
        0.5, (-1, 1), offsets, low, high, masses
    )

    selected = batch.take(np.asarray([1, 0], dtype=np.uintp))
    assert selected.n_rows == 2
    np.testing.assert_array_equal(selected.row_offsets, [0, 3, 6])
    np.testing.assert_array_equal(selected.low_indices, low)
    np.testing.assert_allclose(selected.atom_masses, [0.5, 0.3, 0.2, 0.2, 0.3, 0.5])

    with pytest.raises(ValueError, match="row_offsets"):
        PyQuantizedDistributionBatch.from_arrays(
            0.5, (-1, 1), np.asarray([1, 3], dtype=np.uintp), low[:3], high[:3], masses[:3]
        )
    with pytest.raises(ValueError, match="run-array lengths"):
        PyQuantizedDistributionBatch.from_arrays(
            0.5, (-1, 1), np.asarray([0, 3], dtype=np.uintp), low[:2], high[:3], masses[:3]
        )
    with pytest.raises(ValueError, match="nonnegative"):
        PyQuantizedDistributionBatch.from_arrays(
            0.5,
            (-1, 1),
            np.asarray([0, 3], dtype=np.uintp),
            low[:3],
            high[:3],
            np.asarray([0.2, -0.3, 0.5], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="row position 2"):
        batch.take(np.asarray([2], dtype=np.uintp))
    with pytest.raises(ValueError, match="low_indices must be a contiguous"):
        PyQuantizedDistributionBatch.from_arrays(
            0.5,
            (-1, 1),
            np.asarray([0, 3], dtype=np.uintp),
            np.asarray([-1, 99, 0, 99, 1, 99], dtype=np.int64)[::2],
            high[:3],
            masses[:3],
        )
    with pytest.raises(ValueError, match="contiguous"):
        batch.quantized_mass(np.asarray([0.0, 0.5, 1.0], dtype=np.float64)[::2])


def test_pyo3_packed_public_arrays_normalize_raw_atom_masses():
    batch = PyQuantizedDistributionBatch.from_arrays(
        0.5,
        (0, 2),
        np.asarray([0, 3], dtype=np.uintp),
        np.asarray([0, 1, 2], dtype=np.int64),
        np.asarray([0, 1, 2], dtype=np.int64),
        np.asarray([2.0, 3.0, 5.0], dtype=np.float64),
    )

    np.testing.assert_allclose(batch.atom_masses, [0.2, 0.3, 0.5])


def test_pyo3_packed_array_constructors_reject_empty_logical_rows():
    empty_offsets = np.asarray([0, 0], dtype=np.uintp)
    empty_indices = np.asarray([], dtype=np.int64)
    empty_masses = np.asarray([], dtype=np.float64)

    for constructor in (
        PyQuantizedDistributionBatch.from_arrays,
        PyQuantizedDistributionBatch._from_canonical_arrays,
    ):
        with pytest.raises(ValueError, match=r"row 0 has no runs"):
            constructor(
                1.0,
                (0, 0),
                empty_offsets,
                empty_indices,
                empty_indices,
                empty_masses,
            )


def test_pyo3_packed_malformed_run_error_keeps_row_and_run_context():
    with pytest.raises(ValueError, match=r"row 0 run 0.*reversed"):
        PyQuantizedDistributionBatch.from_arrays(
            1.0,
            (0, 0),
            np.asarray([0, 1], dtype=np.uintp),
            np.asarray([0], dtype=np.int64),
            np.asarray([-1], dtype=np.int64),
            np.asarray([1.0], dtype=np.float64),
        )


def test_pyo3_packed_batch_preserves_large_offset_half_bin_quantization():
    base = 1_000_000_000_000_000
    batch = PyQuantizedDistributionBatch.from_arrays(
        1.0,
        (base, base + 2),
        np.asarray([0, 3, 6], dtype=np.uintp),
        np.asarray([base, base + 1, base + 2] * 2, dtype=np.int64),
        np.asarray([base, base + 1, base + 2] * 2, dtype=np.int64),
        np.asarray([0.2, 0.3, 0.5] * 2, dtype=np.float64),
    )

    values = np.asarray([base + 0.375, base + 0.5], dtype=np.float64)
    np.testing.assert_allclose(batch.quantized_mass(values), [0.2, 0.3])


def test_pyo3_quantized_validation_extreme_is_inside_fitted_domain():
    x, y = collapsed_validation_tail_data()
    model = PyFlowPartitionTree(
        n_rounds=1,
        n_members=1,
        validation_fraction=0.4,
        boundaries_expansion_factor=0.0,
        seed=31,
        dtype_overrides={"y": Domain.quantized_continuous(1.0)},
    )

    model.fit(x, y)

    assert model.quantized_domain_indices == (-100, 1)
    assert len(model.validation_losses) == 1
    assert np.isfinite(model.validation_losses[0]).all()


def test_pyo3_quantized_pickle_round_trip():
    model, x = fitted_quantized_flow()
    restored = pickle.loads(pickle.dumps(model))
    assert restored.target_kind == model.target_kind
    assert restored.quantized_resolution == model.quantized_resolution
    assert restored.quantized_domain_indices == model.quantized_domain_indices
    assert restored.quantized_domain == model.quantized_domain
    assert (
        restored.predict_proba(x.head(1))[0].quantized_mass_segments()
        == model.predict_proba(x.head(1))[0].quantized_mass_segments()
    )


@pytest.mark.parametrize(
    ("dtype_overrides", "message"),
    [
        (
            {1: Domain.continuous()},
            "dtype_overrides keys must be column names as strings",
        ),
        (
            {"y": "continuous"},
            r"dtype_overrides\['y'\] must be a Domain",
        ),
    ],
)
def test_pyo3_rejects_invalid_dtype_override_types(dtype_overrides, message):
    with pytest.raises(TypeError, match=message):
        PyFlowPartitionTree(dtype_overrides=dtype_overrides)


@pytest.mark.parametrize(
    ("domain", "target_values"),
    [
        (Domain.categorical(), ["a", "b", "a", "b"]),
        (Domain.integer(), [0, 1, 2, 3]),
    ],
)
def test_pyo3_rejects_invalid_target_dtype(domain, target_values):
    model = PyFlowPartitionTree(
        n_rounds=1,
        n_members=1,
        dtype_overrides={"y": domain},
    )
    x = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    y = pl.DataFrame({"y": target_values})
    if domain.kind == "categorical":
        y = y.with_columns(pl.col("y").cast(pl.Categorical))

    with pytest.raises(
        ValueError,
        match="flow target logical dtype must be Continuous or QuantizedContinuous",
    ):
        model.fit(x, y)


def test_pyo3_quantized_fits_random_pair_members_and_pickles():
    model = PyFlowPartitionTree(
        n_rounds=2,
        n_members=3,
        seed=29,
        dtype_overrides={"y": Domain.quantized_continuous(0.5)},
    )
    x = pl.DataFrame({"x": np.arange(30, dtype=float)})
    y = pl.DataFrame({"y": np.resize([-0.5, 0.0, 0.5], 30)})
    model.fit(x, y)

    assert model.n_members == 3
    assert len(model.member_layer_counts) == 3
    assert len(model.fitted_learning_rates()) == 3
    assert len(model.validation_losses) == 3

    restored = pickle.loads(pickle.dumps(model))
    actual = restored.predict_pmf(x.head(3), [-0.5, 0.0, 0.5])
    assert np.isfinite(actual).all()
    for distribution in restored.predict_proba(x.head(3)):
        total = sum(
            (hi - lo + 1) * mass
            for lo, hi, mass in distribution.quantized_mass_segments()
        )
        assert total == pytest.approx(1.0, abs=1e-12)


def test_quantized_target_frame_can_query_its_fitted_law():
    x = PTFrame.from_data({"x": np.arange(12.0)})
    values = np.resize([-0.5, 0.0, 0.5], 12)
    y = PTFrame.from_data({"y": values}).with_field(
        "y", logical_dtype="quantized_continuous", resolution=0.5
    )
    model = PyFlowPartitionTree(n_rounds=1, n_members=1, seed=13)
    model.fit(x, y)
    laws = model.predict_distribution(x)
    np.testing.assert_allclose(laws.cdf(y), model.predict_cdf(x, values.tolist()))
    np.testing.assert_allclose(laws.density(y), model.predict_density(x, y))
    np.testing.assert_allclose(laws.probability_mass(y), np.asarray(laws.density(y)) * 0.5)
