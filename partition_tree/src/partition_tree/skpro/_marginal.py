"""Empirical reference mixtures of fitted skpro conditional laws."""

from typing import ClassVar

import numpy as np
import pandas as pd
from skpro.distributions.base import BaseDistribution


class ReferenceMarginalMixin:
    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Mix full conditional forecasts over reference rows matching the observed X.

        Weights are positional and default to equal mass for each reference row.
        Each observed feature tuple must match positive total reference weight.
        """
        from partition_tree._marginal import ordered_reference, prepare_reference

        self.check_is_fitted()
        features, groups, query_groups, index = prepare_reference(
            X, over, reference, reference_sample_weights
        )
        features = ordered_reference(features, self.feature_names_in_)
        if not groups:
            quantized = getattr(self, "target_kind_", None) == "quantized_continuous"
            measure = "mixed" if quantized else "continuous"
            return _ReferenceMixture([], measure, index=index, columns=self._y_columns)

        forecasts = self.predict_proba(features)
        laws = []
        for members in groups:
            positions, weights = zip(*members)
            laws.append((forecasts.iloc[list(positions)], np.asarray(weights)))
        return _ReferenceMixture(
            [laws[i] for i in query_groups],
            forecasts.get_tag("distr:measuretype"),
            index=index,
            columns=forecasts.columns,
        )


class _ReferenceMixture(BaseDistribution):
    """One weighted group of conditional distributions per output row."""

    _tags: ClassVar[dict] = {
        "distr:paramtype": "composite",
        "capabilities:exact": [
            "mean",
            "pdf",
            "log_pdf",
            "pmf",
            "log_pmf",
            "cdf",
            "ppf",
        ],
        "capabilities:approx": ["energy"],
    }

    def __init__(self, laws, measure_type, index=None, columns=None):
        self.laws = laws
        self.measure_type = measure_type
        super().__init__(index=index, columns=columns)
        self.set_tags(**{"distr:measuretype": measure_type})

    def _loc(self, rowidx=None, colidx=None):
        # A label may identify several query rows.
        if rowidx is not None:
            rowidx = pd.Series(np.arange(len(self.index)), index=self.index).loc[rowidx]
        if colidx is not None:
            colidx = pd.Series(np.arange(len(self.columns)), index=self.columns).loc[
                colidx
            ]
        return self._iloc(rowidx, colidx)

    def _iloc(self, rowidx=None, colidx=None):
        if isinstance(rowidx, slice) or np.asarray(rowidx).dtype == bool:
            rowidx = np.arange(len(self.index))[rowidx]
        if isinstance(colidx, slice) or np.asarray(colidx).dtype == bool:
            colidx = np.arange(len(self.columns))[colidx]
        return super()._iloc(rowidx=rowidx, colidx=colidx)

    def _subset_params(self, rowidx, colidx, coerce_scalar=False):
        laws = (
            self.laws
            if rowidx is None
            else [self.laws[i] for i in np.atleast_1d(rowidx)]
        )
        return {"laws": laws, "measure_type": self.measure_type}

    def _boilerplate(self, method, columns=None, **kwargs):
        for name, value in kwargs.items():
            if isinstance(value, pd.DataFrame):
                if value.index.equals(self.index) and value.columns.equals(
                    self.columns
                ):
                    kwargs[name] = value.to_numpy()
            elif self.ndim and np.shape(value) == (len(self.laws),):
                kwargs[name] = np.asarray(value)[:, None]
        return super()._boilerplate(method, columns=columns, **kwargs)

    def _evaluate(self, operation, values=None):
        if 0 in self.shape:
            return np.empty(self.shape)
        args = [None] * len(self.laws) if values is None else np.asarray(values).ravel()
        results = {}
        out = []
        for group, x in zip(self.laws, args):
            key = (id(group), x)
            if key not in results:
                components, weights = group
                results[key] = operation(components, weights, x)
            out.append(results[key])
        return np.asarray(out).reshape(self.shape)

    def _average(self, method, values=None):
        def average(law, weights, x):
            args = () if x is None else (x,)
            return np.average(
                np.asarray(getattr(law, method)(*args)).ravel(), weights=weights
            )

        return self._evaluate(average, values)

    def _log_average(self, method, values):
        from scipy.special import logsumexp

        def log_average(law, weights, x):
            logs = np.asarray(getattr(law, method)(x)).ravel()
            return logsumexp(logs, b=weights) - np.log(weights.sum())

        return self._evaluate(log_average, values)

    def _mean(self):
        return self._average("mean")

    def _var(self):
        def variance(law, weights, _):
            means = np.asarray(law.mean()).ravel()
            center = np.average(means, weights=weights)
            return np.average(
                np.asarray(law.var()).ravel() + (means - center) ** 2, weights=weights
            )

        return self._evaluate(variance)

    def _pdf(self, x):
        return self._average("pdf", x)

    def _pmf(self, x):
        return self._average("pmf", x)

    def _log_pdf(self, x):
        return self._log_average("log_pdf", x)

    def _log_pmf(self, x):
        return self._log_average("log_pmf", x)

    def _cdf(self, x):
        return self._average("cdf", x)

    def _energy_x(self, x):
        return self._average("energy", x)

    def _ppf(self, p):
        return self._evaluate(_mixture_quantile, p)


def _mixture_quantile(law, weights, p):
    """Find the first representable outcome whose weighted CDF reaches p."""
    quantiles = np.asarray(law.ppf(p))
    low, high = quantiles.min().item(), quantiles.max().item()
    if np.isnan(low) or np.isnan(high):
        return np.nan
    if p <= 0:
        return low
    if p >= 1:
        return high

    # Ordered bits permit integer bisection down to adjacent physical outcomes.
    ceiling = np.float64(np.inf).view(np.int64).item()
    floor = -ceiling - 1
    low = _ordered_bits(np.float64(low).view(np.int64).item())
    high = _ordered_bits(np.float64(high).view(np.int64).item())

    def value_at(key):
        return np.int64(_ordered_bits(key)).view(np.float64).item()

    def reaches(key):
        cdfs = np.asarray(law.cdf(value_at(key))).ravel()
        return np.average(cdfs, weights=weights) >= p

    # Component quantiles can round to a support edge or clip an analytic tail.
    step = 1
    while low > floor and reaches(low - 1):
        low = max(floor, low - step)
        step *= 2
    step = 1
    while high < ceiling and not reaches(high):
        high = min(ceiling, high + step)
        step *= 2

    while low < high:
        middle = (low + high) // 2
        if reaches(middle):
            high = middle
        else:
            low = middle + 1
    return value_at(low)


def _ordered_bits(bits):
    """Reverse negative float bit patterns to sort by numeric value."""
    return bits ^ ((1 << 63) - 1) if bits < 0 else bits
