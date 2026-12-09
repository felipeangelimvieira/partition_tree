import gc
import weakref
import warnings
from decimal import Decimal

import numpy as np
import pytest

from pyo3_partition_tree import PyQuantizedDistributionBatch
from partition_tree.skpro._quantized_packed import PackedQuantizedData
from partition_tree.skpro.quantized_distribution import QuantizedDistribution


class LegacyDistribution:
    def __init__(self, segments):
        self.segments = segments

    def quantized_mass_segments(self):
        return self.segments


@pytest.mark.parametrize(
    ("row_offsets", "low_indices", "high_indices", "atom_masses"),
    [
        (
            np.asarray([0], dtype=np.uintp),
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.float64),
        ),
        (
            np.asarray([0, 1, 2], dtype=np.uintp),
            np.asarray([0, 0], dtype=np.int64),
            np.asarray([0, 0], dtype=np.int64),
            np.asarray([1.0, 1.0], dtype=np.float64),
        ),
    ],
    ids=["zero_rows", "two_rows"],
)
def test_quantized_distribution_scalar_requires_exactly_one_packed_row(
    row_offsets, low_indices, high_indices, atom_masses
):
    batch = PyQuantizedDistributionBatch.from_arrays(
        1.0, (0, 0), row_offsets, low_indices, high_indices, atom_masses
    )

    with pytest.raises(ValueError, match="exactly one packed row"):
        QuantizedDistribution(batch, resolution=1.0, scalar=True)


def test_packed_statistics_match_hand_derived_dense_atoms():
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(0, 1, 0.1), (2, 3, 0.4)])],
        0.5,
    )
    representatives = np.asarray([0.0, 0.5, 1.0, 1.5])
    masses = np.asarray([0.1, 0.1, 0.4, 0.4])
    mean = float(np.dot(representatives, masses))
    expected_var = float(np.dot((representatives - mean) ** 2, masses))
    expected_point = float(np.dot(np.abs(representatives - 0.75), masses))
    expected_self = float(
        sum(
            left_mass * right_mass * abs(left - right)
            for left, left_mass in zip(representatives, masses)
            for right, right_mass in zip(representatives, masses)
        )
    )

    np.testing.assert_allclose(packed.mean(), [mean], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(packed.variance(), [expected_var], rtol=1e-14)
    np.testing.assert_allclose(
        packed.energy_at(np.asarray([0.75])), [expected_point], rtol=1e-14
    )
    np.testing.assert_allclose(packed.self_energy(), [expected_self], rtol=1e-14)


def test_packed_statistics_handle_large_odd_offsets_and_overflow():
    low_idx = 9_000_000_000_000_001
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(low_idx, low_idx + 128, 1.0 / 129.0)])],
        1.0,
    )
    assert np.isfinite(packed.mean()).all()
    assert np.isfinite(packed.variance()).all()
    assert np.isfinite(packed.energy_at(np.asarray([float(low_idx)]))).all()
    assert np.isfinite(packed.self_energy()).all()

    overflowing, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(0, 1, 0.5)])], 1e308
    )
    assert np.isposinf(overflowing.variance()[0])


def test_packed_variance_preserves_subnormal_segment_mass():
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(0, 0, 1.0), (1, 2, 5e-324)])],
        1e160,
    )
    expected = Decimal("0.002470328229206233")
    assert packed.variance()[0] == pytest.approx(float(expected), rel=1e-15)


def test_packed_point_energy_ignores_zero_probability_runs_without_warning():
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(0, 0, 1.0), (1, 3, 0.0)])], 1e308
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        energy = packed.energy_at(np.asarray([0.0]))

    np.testing.assert_array_equal(energy, [0.0])


@pytest.mark.parametrize("low_index", [-(2**63), 2**63 - 4])
def test_packed_statistics_support_small_spans_at_i64_boundaries(low_index):
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(low_index, low_index + 3, 0.25)])], 1.0
    )

    assert np.isfinite(packed.mean()).all()
    np.testing.assert_allclose(packed.variance(), [1.25])
    assert np.isfinite(packed.energy_at(np.asarray([float(low_index)]))).all()
    np.testing.assert_allclose(packed.self_energy(), [1.25])


def test_packed_statistics_reject_wide_lattice_rows_before_geometry():
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(-(2**63), 2**63 - 1, 1.0 / 2**64)])], 1.0
    )
    statistics = (
        packed.mean,
        packed.variance,
        lambda: packed.energy_at(np.asarray([0.0])),
        packed.self_energy,
    )

    for statistic in statistics:
        with pytest.raises(ValueError, match=r"lattice span.*2\*\*52"):
            statistic()


class RecordingBatch:
    """Minimal binding-shaped batch used only to observe adapter dispatch."""

    resolution = 0.5
    domain_indices = (0, 0)

    def __init__(self, n_rows, calls=None):
        self.n_rows = n_rows
        self.calls = [] if calls is None else calls

    def take(self, rows):
        rows = np.asarray(rows)
        self.calls.append(("take", rows.copy()))
        return type(self)(len(rows), self.calls)

    def quantized_mass(self, values):
        return self._evaluate("quantized_mass", values)

    def quantized_pdf(self, values):
        return self._evaluate("quantized_pdf", values)

    def quantized_cdf(self, values):
        return self._evaluate("quantized_cdf", values)

    def quantized_quantile(self, values):
        return self._evaluate("quantized_quantile", values)

    def _evaluate(self, name, values):
        values = np.asarray(values)
        self.calls.append((name, values.copy()))
        return np.zeros(len(values), dtype=np.float64)


def test_packed_data_releases_legacy_rows_and_uses_numeric_storage():
    """Catch retaining Python rows instead of transferring their runs to the batch."""
    first = LegacyDistribution([(0, 1, 0.25), (2, 3, 0.25)])
    second = LegacyDistribution([(0, 0, 0.5), (1, 3, 1.0 / 6.0)])
    references = [weakref.ref(first), weakref.ref(second)]

    packed, scalar = PackedQuantizedData.from_source([first, second], 0.5)
    del first, second
    gc.collect()

    assert scalar is False
    assert all(reference() is None for reference in references)
    assert packed.n_rows == 2
    assert packed.row_offsets.tolist() == [0, 2, 4]
    assert packed.nbytes == sum(
        array.nbytes
        for array in (
            packed.row_offsets,
            packed.low_indices,
            packed.high_indices,
            packed.atom_masses,
        )
    )
    assert packed.nbytes <= 40 * 4 + 3 * np.dtype(np.uintp).itemsize

    empty, empty_scalar = PackedQuantizedData.from_source([], 0.5)
    assert empty_scalar is False
    assert empty.n_rows == 0
    assert empty.row_offsets.tolist() == [0]


def test_packed_data_normalizes_arbitrary_legacy_atom_masses():
    packed, _ = PackedQuantizedData.from_source(
        LegacyDistribution([(0, 0, 2.0), (1, 1, 3.0), (2, 2, 5.0)]),
        0.5,
    )

    np.testing.assert_allclose(packed.atom_masses, [0.2, 0.3, 0.5])


def test_packed_data_evaluates_rows_and_preserves_nonfinite_semantics():
    """Catch per-row dispatch or delegation of values the batch cannot evaluate."""
    packed, _ = PackedQuantizedData.from_source(
        [
            LegacyDistribution([(0, 1, 0.5)]),
            LegacyDistribution([(0, 1, 0.5)]),
            LegacyDistribution([(0, 1, 0.5)]),
        ],
        0.5,
    )
    np.testing.assert_allclose(
        packed.mass(np.asarray([0.0, np.inf, np.nan])), [0.5, 0.0, np.nan]
    )
    np.testing.assert_allclose(
        packed.pdf(np.asarray([0.0, -np.inf, np.nan])), [1.0, 0.0, np.nan]
    )
    np.testing.assert_allclose(
        packed.cdf(np.asarray([-np.inf, np.inf, np.nan])), [0.0, 1.0, np.nan]
    )
    np.testing.assert_allclose(
        packed.quantile(np.asarray([0.0, 1.0, np.nan])), [0.0, 0.5, np.nan]
    )
    with pytest.raises(ValueError, match=r"finite and in \[0, 1\]"):
        packed.quantile(np.asarray([0.5, np.inf, 0.5]))
    with pytest.raises(ValueError, match="one value per row"):
        packed.mass(np.asarray([0.0]))


@pytest.mark.parametrize(
    ("low_index", "high_index"),
    [
        (-0.9, 0.0),
        (0.0, 0.9),
        (-(2**63) - 1, 0),
        (0, 2**63),
        (True, 0),
        (0, object()),
    ],
)
def test_packed_data_rejects_lossy_legacy_lattice_indices(low_index, high_index):
    """Catch accepting a source run whose integer support changed while packing."""
    with pytest.raises(ValueError, match=r"invalid quantized row 0 run 0"):
        PackedQuantizedData.from_source(
            LegacyDistribution([(low_index, high_index, 1.0)]), 0.5
        )


def test_packed_data_accepts_exactly_integral_legacy_float_indices():
    """Keep lossless float lattice indices compatible with legacy rows."""
    packed, scalar = PackedQuantizedData.from_source(
        LegacyDistribution([(0.0, 0.0, 1.0)]), 0.5
    )

    assert scalar is True
    assert packed.domain == (0, 0)
    assert packed.low_indices.tolist() == [0]
    assert packed.high_indices.tolist() == [0]


@pytest.mark.parametrize(
    "rows",
    [
        np.asarray([0.5]),
        np.asarray([-1]),
        np.asarray([np.nan]),
        np.asarray([np.inf]),
        np.asarray([np.iinfo(np.uintp).max + 1], dtype=object),
        np.asarray([[0]]),
        [[0], [1, 2]],
        np.asarray([True]),
        np.asarray([object()], dtype=object),
    ],
)
def test_packed_data_take_rejects_non_lossless_positions(rows):
    """Catch NumPy coercion changing or accepting an invalid row position."""
    packed, _ = PackedQuantizedData.from_source(
        [LegacyDistribution([(0, 0, 1.0)]), LegacyDistribution([(0, 0, 1.0)])],
        0.5,
    )

    with pytest.raises(ValueError, match="rows must be a one-dimensional"):
        packed.take(rows)


@pytest.mark.parametrize(
    ("method_name", "values", "evaluator_name", "expected"),
    [
        ("mass", [np.nan, np.nan], "quantized_mass", [np.nan, np.nan]),
        ("pdf", [np.inf, -np.inf], "quantized_pdf", [0.0, 0.0]),
        ("cdf", [np.inf, -np.inf], "quantized_cdf", [1.0, 0.0]),
        (
            "quantile",
            [np.nan, np.nan],
            "quantized_quantile",
            [np.nan, np.nan],
        ),
    ],
)
def test_packed_data_nonfinite_rows_take_once_then_evaluate_once(
    method_name, values, evaluator_name, expected
):
    """Catch bypassing the binding when no row has a finite value to evaluate."""
    batch = RecordingBatch(2)
    packed = PackedQuantizedData(batch)

    np.testing.assert_allclose(getattr(packed, method_name)(values), expected)
    assert len(batch.calls) == 2
    assert batch.calls[0][0] == "take"
    assert batch.calls[0][1].dtype == np.uintp
    assert batch.calls[0][1].flags.c_contiguous
    assert batch.calls[0][1].tolist() == []
    assert batch.calls[1][0] == evaluator_name
    assert batch.calls[1][1].tolist() == []


@pytest.mark.parametrize(
    ("method_name", "evaluator_name"),
    [
        ("mass", "quantized_mass"),
        ("pdf", "quantized_pdf"),
        ("cdf", "quantized_cdf"),
        ("quantile", "quantized_quantile"),
    ],
)
def test_packed_data_zero_rows_evaluate_original_batch_once(
    method_name, evaluator_name
):
    """Catch zero-row evaluation returning before dispatching to the binding."""
    batch = RecordingBatch(0)
    packed = PackedQuantizedData(batch)

    result = getattr(packed, method_name)(np.asarray([], dtype=np.float64))

    assert result.tolist() == []
    assert len(batch.calls) == 1
    assert batch.calls[0][0] == evaluator_name
    assert batch.calls[0][1].tolist() == []
