"""Lazy and materialized joint distributions indexed by prediction rows."""

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Self

import pyarrow as pa
import pyarrow.compute as pc
from pyo3_partition_tree import Domain, PTFrame, PyConditionalDistributions


@dataclass(frozen=True, slots=True)
class _OutputField:
    domain: Domain
    resolution: float | None
    reference_measure: str


def _output_schema(targets, empirical):
    fields = {}
    for name, field in targets.items():
        continuous = field.domain.kind == "continuous" and field.resolution is None
        measure = "lebesgue" if continuous and not empirical else "counting"
        fields[name] = _OutputField(field.domain, field.resolution, measure)
    return MappingProxyType(fields)


def _query_keys(frame):
    if "query_id" not in frame.column_names:
        return pa.array(range(len(frame)), type=pa.int64()), False
    keys = frame.to_arrow().column("query_id")
    if keys.null_count or pc.count_distinct(keys).as_py() != len(keys):
        raise ValueError("query_id must be unique and non-null")
    return keys, True


@dataclass(frozen=True, slots=True)
class _Deferred:
    snapshot: object
    query: PTFrame

    def batch(self):
        return self.snapshot.backend.predict_distribution(self.query)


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
        return replace(self, _source=self._source.batch())

    def _result(self, columns):
        return PTFrame({"query_id": self._keys, **columns})

    def mean(self) -> PTFrame:
        """Return each numeric output's conditional expectation by query row."""
        for name, field in self.schema.items():
            if field.domain.kind == "categorical":
                raise ValueError(f"Mean is undefined for categorical output {name!r}")
        source = self._source
        if isinstance(source, _Deferred) and source.snapshot.direct_mean:
            means = source.snapshot.backend.predict(source.query).to_arrow()
            return self._result({name: means.column(name) for name in self.schema})
        batch = self.materialize()._source
        return self._result({
            name: pa.array(values, type=pa.float64())
            for name, values in zip(self.schema, batch.means(), strict=True)
        })
