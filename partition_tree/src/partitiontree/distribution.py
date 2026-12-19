"""Lazy and materialized joint distributions indexed by prediction rows."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from types import MappingProxyType
from typing import Mapping, Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyo3_partition_tree import Domain, PTFrame, PyConditionalDistributions

from partitiontree.events import _Event


@dataclass(frozen=True, slots=True)
class _OutputField:
    domain: Domain
    resolution: float | None
    reference_measure: str
    dtype: pa.DataType


def _output_schema(targets, empirical):
    fields = {}
    for name, field in targets.items():
        continuous = field.domain.kind == "continuous" and field.resolution is None
        measure = "lebesgue" if continuous and not empirical else "counting"
        fields[name] = _OutputField(field.domain, field.resolution, measure, field.dtype)
    return MappingProxyType(fields)


def _key_values(keys):
    return keys.dictionary_decode() if pa.types.is_dictionary(keys.type) else keys


def _query_keys(frame):
    if "query_id" not in frame.column_names:
        return pa.array(range(len(frame)), type=pa.int64()), False
    keys = frame.to_arrow().column("query_id")
    if keys.null_count or pc.count_distinct(_key_values(keys)).as_py() != len(keys):
        raise ValueError("query_id must be unique and non-null")
    return keys, True


@dataclass(frozen=True, slots=True)
class _Deferred:
    snapshot: object
    query: PTFrame

    def batch(self, names):
        batch = self.snapshot.backend.predict_distribution(self.query)
        if names != list(self.snapshot.outputs):
            return batch.select_outputs(names)
        return batch


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Distribution:
    """One joint predictive distribution per query row.

    Obtain a distribution with a fitted estimator's predict(query). The schema
    describes the named outputs and their measures. Materialize a prediction
    to reuse it independently of the fitted state and query features.
    """

    _source: _Deferred | PyConditionalDistributions
    schema: Mapping[str, _OutputField]
    _keys: pa.Array
    _supplied_keys: bool

    @classmethod
    def _defer(cls, snapshot, query, keys, supplied):
        return cls(_Deferred(snapshot, query), snapshot.outputs, keys, supplied)

    def __repr__(self):
        return (f"Distribution(rows={len(self._keys)}, outputs={list(self.schema)}, "
                f"materialized={self.is_materialized})")

    @property
    def is_materialized(self) -> bool:
        """Whether the distribution owns its standalone Rust batch."""
        return not isinstance(self._source, _Deferred)

    def materialize(self) -> Self:
        """Return an independent, reusable prediction for the selected outputs."""
        if self.is_materialized:
            return self
        return replace(self, _source=self._source.batch(list(self.schema)))

    def marginal(self, names: Sequence[str]) -> Self:
        """Keep the joint distribution of the named outputs in the given order."""
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise TypeError("Expected a sequence of output names")
        names = list(names)
        if not names or not all(isinstance(name, str) for name in names):
            raise ValueError("Select at least one named output")
        if len(names) != len(set(names)):
            raise ValueError("Output names must be unique")
        for name in names:
            if name not in self.schema:
                raise ValueError(f"Unknown output {name!r}")
        schema = MappingProxyType({name: self.schema[name] for name in names})
        source = self._source.select_outputs(names) if self.is_materialized else self._source
        return replace(self, _source=source, schema=schema)

    def _result(self, columns):
        return PTFrame({"query_id": self._keys, **columns})

    def probability(self, event: _Event) -> PTFrame:
        """Integrate a joint event built from comparisons of named fields."""
        if not isinstance(event, _Event):
            raise TypeError("Expected an event built with partitiontree.field")
        terms = event.resolve(self.schema)
        values = self.materialize()._source.probability(terms)
        return self._result({"probability": pa.array(values, type=pa.float64())})

    def sample(self, n: int, seed: int | None = None) -> PTFrame:
        """Draw n joint outcomes per row in query order with zero-based draw numbers."""
        if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
            raise ValueError("n must be a positive integer")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64
        ):
            raise ValueError("seed must be an unsigned 64-bit integer")
        n = int(n)
        draws = self.materialize()._source.sample(n, seed).to_arrow()
        positions = np.arange(len(draws), dtype=np.int64)
        columns = {"query_id": self._keys.take(positions // n), "draw": positions % n}
        domains = {}
        for name, field in self.schema.items():
            values = draws.column(name)
            if field.domain.kind == "categorical":
                values = values.cast(field.dtype)
                domains[name] = field.domain
            columns[name] = values
        return PTFrame(columns, schema=domains)

    def density(self, observed: PTFrame) -> PTFrame:
        """Evaluate paired joint densities or masses, matching supplied row keys."""
        if not isinstance(observed, PTFrame):
            raise TypeError("observed must be a PTFrame")
        if len(observed) != len(self._keys):
            raise ValueError("Expected one observation per query row")
        names = set(observed.column_names) - {"query_id"}
        if names != self.schema.keys():
            raise ValueError(f"Expected observations for {list(self.schema)}")
        if "query_id" in observed.column_names:
            keys, _ = _query_keys(observed)
            if self._supplied_keys:
                indices = pc.index_in(_key_values(self._keys), value_set=_key_values(keys))
                if indices.null_count:
                    raise ValueError("Observed query_id values must match the query")
                observed = observed.take(indices.to_pylist())
        observed = observed.select(list(self.schema))
        values = observed.to_arrow()
        for name, field in observed.schema.items():
            if field.observation != "point":
                raise ValueError(f"Expected point observations for {name!r}")
            column = values.column(name)
            if column.null_count or (
                pa.types.is_floating(column.type) and pc.any(pc.invert(pc.is_finite(column))).as_py()
            ):
                raise ValueError(f"Expected finite, non-null observations for {name!r}")
            expected = self.schema[name]
            if field.reference_measure and field.reference_measure != expected.reference_measure:
                raise ValueError(f"Incompatible reference measure for {name!r}")
            if expected.domain.kind != "categorical" and field.domain.kind == "categorical":
                raise ValueError(f"Expected numeric observations for {name!r}")
        scores = self.materialize()._source.point_density(observed)
        return self._result({"density": pa.array(scores, type=pa.float64())})

    def _require_numeric(self, operation):
        for name, field in self.schema.items():
            if field.domain.kind == "categorical":
                raise ValueError(f"{operation} is undefined for categorical output {name!r}")

    def quantile(self, p: float) -> PTFrame:
        """Return the marginal quantile of each selected ordered output."""
        if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
            raise ValueError("p must be a scalar probability in [0, 1]")
        self._require_numeric("Quantile")
        result = self.materialize()._source.quantiles(float(p)).to_arrow()
        return self._result({name: result.column(name) for name in self.schema})

    def mean(self) -> PTFrame:
        """Return each numeric output's conditional expectation by query row."""
        self._require_numeric("Mean")
        source = self._source
        if isinstance(source, _Deferred) and source.snapshot.direct_mean:
            means = source.snapshot.backend.predict(source.query).to_arrow()
            return self._result({name: means.column(name) for name in self.schema})
        batch = self.materialize()._source
        return self._result({
            name: pa.array(values, type=pa.float64())
            for name, values in zip(self.schema, batch.means(), strict=True)
        })
