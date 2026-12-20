"""Public labels and treatment values for native prediction distributions."""

import polars as pl

from partitiontree import PTFrame
from partitiontree._adapter import _rename


class PiecewiseDistribution:
    """Expose a native distribution using the adapter's target labels."""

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
        categories = self._categories.get(native_name)
        # NativeColumn assigns probability indices in sorted string-label order.
        return [categories[key] for key in sorted(categories)] if categories is not None else None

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


class AliasedDistributions:
    """Translate public target names for native batch inputs and results."""

    def __init__(self, native, aliases):
        self._native = native
        self._aliases = aliases

    def __len__(self):
        return len(self._native)

    def _inputs(self, y):
        return _rename(y if isinstance(y, PTFrame) else PTFrame(y), self._aliases)

    def density(self, y):
        return self._native.density(self._inputs(y))

    def probability_mass(self, y):
        return self._native.probability_mass(self._inputs(y))

    def cdf(self, y):
        return self._native.cdf(self._inputs(y))

    def mean(self):
        return self._native.mean()

    def means(self):
        return self._native.means()

    def point_density(self, y):
        return self._native.point_density(self._inputs(y))

    def _input_name(self, name):
        if name in self._aliases.values():
            raise ValueError(f"unknown output {name!r}")
        return self._aliases.get(name, name)

    def _public_frame(self, frame):
        return _rename(frame, {alias: name for name, alias in self._aliases.items()})

    def probability(self, constraints):
        return self._native.probability([
            (self._input_name(name), operator, value)
            for name, operator, value in constraints
        ])

    def sample(self, n, seed=None):
        return self._public_frame(self._native.sample(n, seed))

    def quantiles(self, p):
        return self._public_frame(self._native.quantiles(p))

    def select_outputs(self, names):
        return type(self)(self._native.select_outputs([
            self._input_name(name) for name in names
        ]), self._aliases)

    def quantile(self, probabilities):
        return self._public_frame(self._native.quantile(probabilities))

    def take(self, indices):
        return type(self)(self._native.take(indices), self._aliases)

    def weighted_mixture(self, groups, query_groups):
        return type(self)(
            self._native.weighted_mixture(groups, query_groups), self._aliases
        )


class TreatmentDistributions:
    """Evaluate treatment distributions with the adapter's fitted input encoding."""

    def __init__(self, native, categories):
        self._native = native
        self._categories = categories

    def __len__(self):
        return len(self._native)

    def _treatments(self, values):
        from partitiontree._marginal import _pandas_feature_dtype
        from partitiontree.utils import _coerce_density_treatment_dataframe, _density_frame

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
