"""Public labels and treatment values for native prediction distributions."""

import polars as pl

from partition_tree import PTFrame

from partition_tree._marginal import _pandas_feature_dtype
from partition_tree.utils import (
    _coerce_density_treatment_dataframe,
    _density_frame,
)


class PiecewiseDistribution:
    """Expose a native law using the fitted caller's target labels."""

    def __init__(self, native, names, categories=None):
        self._native = native
        self._names = names
        self._categories = categories or {}

    def __getattr__(self, name):
        return getattr(self._native, name)

    def _rename(self, values):
        return {self._names.get(name, name): value for name, value in values.items()}

    def mean(self):
        return self._rename(self._native.mean())

    def category_probabilities(self):
        return self._rename(self._native.category_probabilities())

    def categorical_domain_names(self, column):
        native_name = {public: name for name, public in self._names.items()}.get(column, column)
        values = self._native.categorical_domain_names(native_name)
        if values is None:
            return None
        categories = self._categories.get(native_name, {})
        return [categories.get(value, value) for value in values]

    def cells(self):
        cells = self._native.cells()
        for cell in cells:
            for name, partition in cell["partitions"].items():
                if "categories" in partition:
                    categories = self._categories.get(name, {})
                    partition["categories"] = [
                        categories.get(value, value) for value in partition["categories"]
                    ]
            for field in (
                "partitions", "reference_numeric_first_moments", "reference_categorical_masses"
            ):
                cell[field] = self._rename(cell[field])
        return cells


class TreatmentDistributions:
    """Evaluate native treatment laws with the adapter's fitted input encoding."""

    def __init__(self, native, categories):
        self._native = native
        self._categories = categories

    def __len__(self):
        return len(self._native)

    def _treatments(self, values):
        if isinstance(values, PTFrame):
            return values
        if isinstance(values, pl.DataFrame):
            values = values.to_pandas(types_mapper=_pandas_feature_dtype)
        values = _coerce_density_treatment_dataframe(values)
        return _density_frame(values, self._categories)[0]

    def density(self, values):
        return self._native.density(self._treatments(values))

    def probability_mass(self, values):
        return self._native.probability_mass(self._treatments(values))

    def cdf(self, values):
        return self._native.cdf(self._treatments(values))

    def mean(self):
        return self._native.mean()

    def quantile(self, probabilities):
        return self._native.quantile(probabilities)

    def take(self, indices):
        return type(self)(self._native.take(indices), self._categories)

    def weighted_mixture(self, groups, query_groups):
        return type(self)(
            self._native.weighted_mixture(groups, query_groups), self._categories
        )
