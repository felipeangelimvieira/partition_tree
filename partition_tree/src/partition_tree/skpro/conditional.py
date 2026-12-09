"""A labeled scalar skpro distribution over a batch of native conditional laws."""

import numpy as np
import pandas as pd
from partition_tree import PTFrame
from skpro.distributions.base import BaseDistribution


class ConditionalDistribution(BaseDistribution):
    """Scalar forecasts backed by native, row-aligned conditional laws.

    The native density uses the estimator's fitted reference measure. For an
    empirical forecast skpro's PMF is the conditional probability at a target
    atom, and its continuous PDF is zero. Optional means are exact numeric
    expectations for each row supplied by the estimator.
    """

    _tags = {
        "distr:paramtype": "nonparametric",
        "broadcast_init": "off",
        "capabilities:exact": ["cdf", "ppf", "pmf", "pdf", "mean"],
    }

    def __init__(
        self,
        batch,
        target_name,
        measure_type,
        means=None,
        index=None,
        columns=None,
        scalar=False,
    ):
        self.batch = batch
        self.target_name = target_name
        self.measure_type = measure_type
        self.means = means
        self.scalar = scalar
        if measure_type not in {"continuous", "discrete", "mixed"}:
            raise ValueError("Expected a continuous, discrete or mixed distribution")
        if scalar:
            if len(batch) != 1 or index is not None or columns is not None:
                raise ValueError("A scalar distribution requires one unlabeled row")
        else:
            index = pd.RangeIndex(len(batch)) if index is None else index
            columns = pd.Index([target_name]) if columns is None else columns
            if len(index) != len(batch) or len(columns) != 1:
                raise ValueError("Expected one label per row and one target column")
        if means is not None and np.asarray(means).size != len(batch):
            raise ValueError("Expected one mean per row")
        super().__init__(index=index, columns=columns)
        self.set_tags(**{"distr:measuretype": measure_type})

    def _values(self, values):
        arr = np.asarray(values)
        if arr.size == 1:
            return np.full(len(self.batch), arr.item(), dtype=arr.dtype)
        return arr.reshape(len(self.batch))

    def _output(self, values):
        values = np.asarray(values)
        return values.item() if self.scalar else values.reshape(-1, 1)

    def _query(self, method, x):
        values = PTFrame.from_data({self.target_name: self._values(x)})
        return self._output(getattr(self.batch, method)(values))

    def _pdf(self, x):
        if self.measure_type == "discrete":
            return self._output(np.zeros(len(self.batch)))
        return self._query("density", x)

    def _pmf(self, x):
        if self.measure_type == "continuous":
            return self._output(np.zeros(len(self.batch)))
        return self._query("probability_mass", x)

    def _cdf(self, x):
        return self._query("cdf", x)

    def _ppf(self, p):
        return self._output(self.batch.quantile(self._values(p)).to_arrow().column(0).to_numpy())

    def _mean(self):
        return self._output(self.batch.mean() if self.means is None else self.means)

    def _iloc(self, rowidx=None, colidx=None):
        if isinstance(rowidx, slice):
            rowidx = np.arange(len(self.index))[rowidx]
        if isinstance(colidx, slice):
            colidx = np.arange(len(self.columns))[colidx]
        return super()._iloc(rowidx=rowidx, colidx=colidx)

    def _subset_params(self, rowidx, colidx, coerce_scalar=False):
        if rowidx is None:
            return self._get_dist_params()
        positions = np.atleast_1d(np.arange(len(self.batch))[rowidx])
        return {
            "batch": self.batch.take(positions.tolist()),
            "target_name": self.target_name,
            "measure_type": self.measure_type,
            "means": None
            if self.means is None
            else np.asarray(self.means).reshape(-1)[positions],
            "scalar": bool(coerce_scalar),
        }
