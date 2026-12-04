"""Packed skpro distribution for quantized-continuous outcomes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from skpro.distributions.base import BaseDistribution

from partition_tree.skpro._quantized_packed import PackedQuantizedData
from partition_tree.skpro.distribution import _coerce_1d_per_instance


class QuantizedDistribution(BaseDistribution):
    """Per-row distribution backed by one packed lattice-mass batch."""

    _tags = {
        "authors": ["felipeangelimvieira"],
        "capabilities:approx": [],
        "capabilities:exact": [
            "mean",
            "var",
            "energy",
            "pdf",
            "log_pdf",
            "pmf",
            "log_pmf",
            "cdf",
            "ppf",
        ],
        "distr:measuretype": "mixed",
        "distr:paramtype": "nonparametric",
        "broadcast_init": "off",
    }

    def __init__(
        self,
        rust_distributions,
        resolution,
        index=None,
        columns=None,
        scalar=None,
    ):
        packed, inferred_scalar = PackedQuantizedData.from_source(
            rust_distributions, resolution
        )
        self.rust_distributions = packed
        self.resolution = float(resolution)
        self.scalar = inferred_scalar if scalar is None else bool(scalar)

        if self.scalar:
            if packed.n_rows != 1:
                raise ValueError(
                    "scalar QuantizedDistribution requires exactly one packed row"
                )
            if index is not None or columns is not None:
                raise ValueError(
                    "scalar QuantizedDistribution requires index=None and columns=None"
                )
            super().__init__(index=None, columns=None)
            return

        self.index = pd.RangeIndex(packed.n_rows) if index is None else index
        self.columns = pd.Index([0]) if columns is None else columns
        if len(self.index) != packed.n_rows:
            raise ValueError("index length must match packed quantized rows")
        if len(self.columns) != 1:
            raise ValueError("QuantizedDistribution requires one column")
        super().__init__(index=self.index, columns=self.columns)

    def _coerce_to_self_index_np(self, x, flatten=False):
        """Interpret row vectors as one value for each row distribution."""
        if self.ndim > 0 and not flatten:
            values = np.asarray(x)
            n_instances = self.rust_distributions.n_rows
            if values.shape in {(n_instances,), (1, n_instances)}:
                x = values.reshape(n_instances, 1)
        return super()._coerce_to_self_index_np(x, flatten=flatten)

    def _eval_outcomes(self, values, method_name: str, value_name: str):
        if self.ndim == 0:
            value = float(np.asarray(values, dtype=float))
            result = getattr(self.rust_distributions, method_name)(
                np.asarray([value], dtype=np.float64)
            )
            return float(result[0])

        values = _coerce_1d_per_instance(
            values, self.rust_distributions.n_rows, value_name
        )
        out = getattr(self.rust_distributions, method_name)(values)
        return pd.DataFrame(out, index=self.index, columns=self.columns)

    def _pdf(self, x):
        return self._eval_outcomes(x, "pdf", "x")

    def _pmf(self, x):
        return self._eval_outcomes(x, "mass", "x")

    def _log_pdf(self, x):
        mass = self._eval_outcomes(x, "mass", "x")
        if self.ndim == 0:
            if np.isnan(mass):
                return float("nan")
            if mass == 0.0:
                return float("-inf")
            return math.log(mass) - math.log(self.resolution)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.log(mass.to_numpy()) - np.log(self.resolution)
        return pd.DataFrame(out, index=self.index, columns=self.columns)

    def _log_pmf(self, x):
        mass = self._eval_outcomes(x, "mass", "x")
        if self.ndim == 0:
            if np.isnan(mass):
                return float("nan")
            if mass == 0.0:
                return float("-inf")
            return math.log(mass)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.log(mass.to_numpy())
        return pd.DataFrame(out, index=self.index, columns=self.columns)

    def _cdf(self, x):
        return self._eval_outcomes(x, "cdf", "x")

    def _ppf(self, p):
        return self._eval_outcomes(p, "quantile", "p")

    def _mean(self):
        out = self.rust_distributions.mean()
        if self.ndim == 0:
            return float(out[0])
        return pd.DataFrame(out, index=self.index, columns=self.columns)

    def _var(self):
        out = self.rust_distributions.variance()
        if self.ndim == 0:
            return float(out[0])
        return pd.DataFrame(out, index=self.index, columns=self.columns)

    def _energy_x(self, x):
        if self.ndim == 0:
            value = float(np.asarray(x, dtype=float))
            return float(self.rust_distributions.energy_at(np.asarray([value]))[0])
        values = _coerce_1d_per_instance(x, self.rust_distributions.n_rows, "x")
        return self.rust_distributions.energy_at(values).reshape(-1, 1)

    def _energy_self(self):
        out = self.rust_distributions.self_energy()
        if self.ndim == 0:
            return float(out[0])
        return out.reshape(-1, 1)

    def _iloc(self, rowidx=None, colidx=None):
        """Resolve masks and slices before skpro delegates to ``Index.take``."""
        if rowidx is not None:
            rowidx = pd.api.indexers.check_array_indexer(self.index, rowidx)
        if colidx is not None:
            colidx = pd.api.indexers.check_array_indexer(self.columns, colidx)
        if isinstance(rowidx, slice) or np.asarray(rowidx).dtype == bool:
            rowidx = np.arange(len(self.index))[rowidx]
        if isinstance(colidx, slice) or np.asarray(colidx).dtype == bool:
            colidx = np.arange(len(self.columns))[colidx]
        return super()._iloc(rowidx=rowidx, colidx=colidx)

    def _subset_params(self, rowidx, colidx, coerce_scalar=False):
        params = self._get_dist_params()
        if rowidx is None or self.ndim == 0:
            return params
        positions = np.atleast_1d(
            np.arange(self.rust_distributions.n_rows)[rowidx]
        ).astype(np.uintp)
        return {
            "rust_distributions": self.rust_distributions.take(positions),
            "resolution": self.resolution,
            "scalar": bool(coerce_scalar),
        }
