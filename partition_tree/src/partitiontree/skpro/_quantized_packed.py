"""Packed storage and batched evaluation for quantized distributions."""

from __future__ import annotations

import math

import numpy as np
from pyo3_partition_tree import (
    PyPiecewiseDistribution,
    PyQuantizedDistributionBatch,
)


_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_UINTP_MAX = np.iinfo(np.uintp).max


def _lossless_integer(value, minimum: int, maximum: int) -> int:
    """Accept only built-in/NumPy integers and exactly integral finite floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("boolean values are not positions")
    if isinstance(value, (int, np.integer)):
        integer = int(value)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or not value.is_integer():
            raise ValueError("value must be finite and losslessly integral")
        integer = int(value)
    else:
        raise ValueError("value must be an integer or exactly integral float")
    if integer < minimum or integer > maximum:
        raise ValueError("integer is outside the supported range")
    return integer


class PackedQuantizedData:
    """Own a validated Rust quantized-distribution batch."""

    __slots__ = ("batch",)

    def __init__(self, batch: PyQuantizedDistributionBatch):
        self.batch = batch

    def __getstate__(self):
        return (self.resolution, self.domain, self.row_offsets, self.low_indices,
                self.high_indices, self.atom_masses)

    def __setstate__(self, state):
        self.batch = PyQuantizedDistributionBatch._from_canonical_arrays(*state)

    @classmethod
    def from_source(cls, source, resolution: float):
        """Pack scalar or row-wise distributions and reuse existing batches."""
        resolution = float(resolution)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("resolution must be positive and finite")
        if isinstance(source, cls):
            if source.resolution != resolution:
                raise ValueError("resolution must match the packed data")
            return source, False
        if isinstance(source, PyQuantizedDistributionBatch):
            if source.resolution != resolution:
                raise ValueError("resolution must match the packed batch")
            return cls(source), False

        scalar = hasattr(source, "quantized_mass_segments")
        rows = [source] if scalar else list(source)
        trusted_canonical_rows = bool(rows) and all(
            type(row) is PyPiecewiseDistribution for row in rows
        )
        row_offsets = [0]
        low_indices = []
        high_indices = []
        atom_masses = []
        domain = None
        for row_number, row in enumerate(rows):
            segments = list(row.quantized_mass_segments())
            if not segments:
                raise ValueError(f"quantized row {row_number} has no mass segments")
            parsed = []
            for run_number, segment in enumerate(segments):
                try:
                    low_idx, high_idx, atom_mass = segment
                    parsed.append(
                        (
                            _lossless_integer(low_idx, _I64_MIN, _I64_MAX),
                            _lossless_integer(high_idx, _I64_MIN, _I64_MAX),
                            float(atom_mass),
                        )
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"invalid quantized row {row_number} run {run_number}"
                    ) from exc
            row_domain = (parsed[0][0], parsed[-1][1])
            if domain is None:
                domain = row_domain
            elif row_domain != domain:
                raise ValueError(
                    f"quantized row {row_number} has domain {row_domain}, "
                    f"expected {domain}"
                )
            for low_idx, high_idx, atom_mass in parsed:
                low_indices.append(low_idx)
                high_indices.append(high_idx)
                atom_masses.append(atom_mass)
            row_offsets.append(len(low_indices))

        # Use a canonical domain for an empty list.
        if domain is None:
            domain = (0, 0)
        # A homogeneous low-level row list has already passed the Rust
        # quantized segment path below. Preserve its canonical atom-mass bits;
        # the public constructor normalizes arbitrary or mixed sources.
        from_arrays = (
            PyQuantizedDistributionBatch._from_canonical_arrays
            if trusted_canonical_rows
            else PyQuantizedDistributionBatch.from_arrays
        )
        batch = from_arrays(
            resolution,
            domain,
            np.asarray(row_offsets, dtype=np.uintp),
            np.asarray(low_indices, dtype=np.int64),
            np.asarray(high_indices, dtype=np.int64),
            np.asarray(atom_masses, dtype=np.float64),
        )
        return cls(batch), scalar

    @property
    def resolution(self) -> float:
        return self.batch.resolution

    @property
    def domain(self) -> tuple[int, int]:
        return self.batch.domain_indices

    @property
    def row_offsets(self) -> np.ndarray:
        return np.asarray(self.batch.row_offsets)

    @property
    def low_indices(self) -> np.ndarray:
        return np.asarray(self.batch.low_indices)

    @property
    def high_indices(self) -> np.ndarray:
        return np.asarray(self.batch.high_indices)

    @property
    def atom_masses(self) -> np.ndarray:
        return np.asarray(self.batch.atom_masses)

    @property
    def n_rows(self) -> int:
        return self.batch.n_rows

    @property
    def nbytes(self) -> int:
        return self.batch.nbytes

    def take(self, rows) -> "PackedQuantizedData":
        error = (
            "rows must be a one-dimensional sequence of finite, "
            "non-negative, losslessly integral positions"
        )
        try:
            positions = np.asarray(rows)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        if positions.ndim != 1:
            raise ValueError(error)
        try:
            rows = np.empty(len(positions), dtype=np.uintp)
            for position, value in enumerate(positions):
                rows[position] = _lossless_integer(value, 0, _UINTP_MAX)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        rows = np.ascontiguousarray(rows, dtype=np.uintp)
        return type(self)(self.batch.take(rows))

    def mass(self, values) -> np.ndarray:
        return self._evaluate(values, "quantized_mass", "mass")

    def pdf(self, values) -> np.ndarray:
        return self._evaluate(values, "quantized_pdf", "pdf")

    def cdf(self, values) -> np.ndarray:
        return self._evaluate(values, "quantized_cdf", "cdf")

    def quantile(self, values) -> np.ndarray:
        return self._evaluate(values, "quantized_quantile", "quantile")

    def _row_geometry(self, row):
        """Return numeric, anchor-relative geometry for one packed row."""
        start = int(self.row_offsets[row])
        stop = int(self.row_offsets[row + 1])
        lows = self.low_indices[start:stop]
        highs = self.high_indices[start:stop]
        row_low = int(lows[0])
        row_high = int(highs[-1])
        if row_high - row_low >= 2**52:
            raise ValueError(
                "packed quantized statistics require a row lattice span "
                "below 2**52"
            )
        counts = (highs - lows + 1).astype(np.float64)
        probabilities = counts * self.atom_masses[start:stop]
        anchor_position = int(np.argmax(probabilities))
        anchor = int(lows[anchor_position]) + (
            int(counts[anchor_position]) - 1
        ) // 2
        relative_lows = lows - anchor
        relative_highs = highs - anchor
        midpoints = relative_lows + 0.5 * (relative_highs - relative_lows)
        return (
            anchor,
            relative_lows,
            relative_highs,
            counts,
            probabilities,
            midpoints,
        )

    def mean(self) -> np.ndarray:
        """Return the expected representative for each packed row."""
        output = np.empty(self.n_rows, dtype=np.float64)
        for row in range(self.n_rows):
            anchor, _, _, _, probabilities, midpoints = self._row_geometry(row)
            mean_offset = math.fsum(
                float(value) for value in probabilities * midpoints
            )
            output[row] = (
                float(anchor) * self.resolution + mean_offset * self.resolution
            )
        return output

    def variance(self) -> np.ndarray:
        """Return the representative variance for each packed row."""
        output = np.empty(self.n_rows, dtype=np.float64)
        for row in range(self.n_rows):
            anchor, _, _, counts, probabilities, midpoints = self._row_geometry(row)
            mean_offset = math.fsum(
                float(value) for value in probabilities * midpoints
            )
            within = np.where(
                counts == 1.0,
                0.0,
                ((counts - 1.0) * (counts + 1.0) / 12.0),
            )
            with np.errstate(over="ignore", invalid="ignore"):
                sqrt_p = np.sqrt(probabilities)
                within_scaled = sqrt_p * np.sqrt(within) * self.resolution
                between_scaled = (
                    sqrt_p
                    * np.abs(midpoints - mean_offset)
                    * self.resolution
                )
                contributions = np.column_stack(
                    (within_scaled**2, between_scaled**2)
                ).reshape(-1)
            if np.any(np.isposinf(contributions)):
                output[row] = np.inf
                continue
            try:
                output[row] = math.fsum(float(value) for value in contributions)
            except OverflowError:
                output[row] = np.inf
        return output

    def energy_at(self, values) -> np.ndarray:
        """Return the expected absolute distance to one value per packed row."""
        values = np.ascontiguousarray(values, dtype=np.float64)
        if values.shape != (self.n_rows,):
            raise ValueError("energy_at requires one value per row")

        output = np.empty(self.n_rows, dtype=np.float64)
        for row, value in enumerate(values):
            if np.isnan(value):
                output[row] = np.nan
                continue
            if np.isinf(value):
                output[row] = np.inf
                continue

            (
                anchor,
                relative_lows,
                relative_highs,
                counts,
                probabilities,
                _,
            ) = self._row_geometry(row)
            query_offset = float(value) - float(anchor) * self.resolution
            if not math.isfinite(query_offset):
                output[row] = np.inf
                continue

            search_low = int(relative_lows[0])
            search_high = int(relative_highs[-1])
            last_included = None
            while search_low <= search_high:
                midpoint = search_low + (search_high - search_low) // 2
                if midpoint * self.resolution <= query_offset:
                    last_included = midpoint
                    search_low = midpoint + 1
                else:
                    search_high = midpoint - 1

            if last_included is None:
                left_counts = np.zeros_like(counts)
            else:
                left_counts = np.clip(
                    last_included - relative_lows + 1,
                    0,
                    counts,
                )
            active = probabilities != 0.0
            active_lows = relative_lows[active]
            active_counts = counts[active]
            active_probabilities = probabilities[active]
            active_left_counts = left_counts[active]
            active_right_counts = active_counts - active_left_counts
            per_run_energy = np.zeros_like(active_probabilities)
            left = active_left_counts != 0.0
            right = active_right_counts != 0.0
            with np.errstate(over="ignore", invalid="ignore"):
                left_midpoints = active_lows + 0.5 * (active_left_counts - 1.0)
                right_midpoints = (
                    active_lows
                    + active_left_counts
                    + 0.5 * (active_right_counts - 1.0)
                )
                per_run_energy[left] += (
                    active_left_counts[left] / active_counts[left]
                    * (
                        query_offset
                        - left_midpoints[left] * self.resolution
                    )
                )
                per_run_energy[right] += (
                    active_right_counts[right] / active_counts[right]
                    * (
                        right_midpoints[right] * self.resolution
                        - query_offset
                    )
                )
                contributions = active_probabilities * per_run_energy
            if np.any(~np.isfinite(contributions)):
                output[row] = np.inf
                continue
            try:
                output[row] = math.fsum(
                    float(value) for value in contributions
                )
            except OverflowError:
                output[row] = np.inf
        return output

    def self_energy(self) -> np.ndarray:
        """Return the expected pairwise absolute distance for each packed row."""
        output = np.empty(self.n_rows, dtype=np.float64)
        for row in range(self.n_rows):
            _, _, _, counts, probabilities, midpoints = self._row_geometry(row)
            previous_probability = np.concatenate(
                ([0.0], np.cumsum(probabilities[:-1]))
            )
            previous_first = np.concatenate(
                ([0.0], np.cumsum((probabilities * midpoints)[:-1]))
            )
            diagonal = (
                probabilities**2
                * (counts - 1.0)
                * (counts + 1.0)
                / (3.0 * counts)
            )
            cross = 2.0 * probabilities * (
                midpoints * previous_probability - previous_first
            )
            try:
                output[row] = self.resolution * math.fsum(
                    float(value)
                    for value in np.column_stack((diagonal, cross)).reshape(-1)
                )
            except OverflowError:
                output[row] = np.inf
        return output

    def _evaluate(self, values, evaluator_name: str, operation: str) -> np.ndarray:
        values = np.ascontiguousarray(values, dtype=np.float64)
        if values.shape != (self.n_rows,):
            raise ValueError(f"{operation} requires one value per row")

        nan_mask = np.isnan(values)
        if operation == "quantile":
            selected = ~nan_mask
            if np.any(~np.isfinite(values[selected])) or np.any(
                (values[selected] < 0.0) | (values[selected] > 1.0)
            ):
                raise ValueError("alpha must be finite and in [0, 1]")
            output = np.full(self.n_rows, np.nan, dtype=np.float64)
        elif operation == "cdf":
            selected = np.isfinite(values)
            output = np.where(values < 0.0, 0.0, 1.0).astype(np.float64)
            output[nan_mask] = np.nan
        else:
            selected = np.isfinite(values)
            output = np.zeros(self.n_rows, dtype=np.float64)
            output[nan_mask] = np.nan

        if np.all(selected):
            batch = self.batch
            selected_values = values
        else:
            positions = np.ascontiguousarray(
                np.flatnonzero(selected), dtype=np.uintp
            )
            batch = self.take(positions).batch
            selected_values = np.ascontiguousarray(values[selected], dtype=np.float64)

        evaluated = np.asarray(
            getattr(batch, evaluator_name)(selected_values), dtype=np.float64
        )
        if evaluated.shape != selected_values.shape:
            raise ValueError(f"{operation} evaluator must return one value per row")
        output[selected] = evaluated
        return output
