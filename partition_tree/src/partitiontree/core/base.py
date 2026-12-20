"""Fitting, schema validation and prediction snapshots for native estimators."""

from dataclasses import dataclass
from typing import Mapping, Self

import pyarrow as pa

from pyo3_partition_tree import PTFrame, TARGET_PREFIX
from skbase.base import BaseEstimator

from partitiontree.distribution import Distribution, _output_schema, _query_keys


def _require_frame(value, role):
    if not isinstance(value, PTFrame):
        raise TypeError(f"{role} must be a PTFrame")


def _align(frame, expected, role, *, outcome=False):
    actual = frame.schema
    if actual.keys() != expected.keys():
        raise ValueError(f"{role} must have columns {list(expected)}, got {list(actual)}")
    for name, field in expected.items():
        other = actual[name]
        if (outcome and field.domain.kind == other.domain.kind == "continuous"
                and (field.resolution == other.resolution
                     or (other.resolution is None and other.observation == "point"))):
            continue
        if (field.domain.kind, field.resolution, field.observation) != (
            other.domain.kind, other.resolution, other.observation
        ):
            raise ValueError(f"{role} field {name!r} has an incompatible domain or observation")
    return frame.select(list(expected))


def _restore_snapshot(backend, feature_schema: pa.Schema, target_schema: pa.Schema,
                      direct_mean: bool) -> "_FittedSnapshot":
    features = PTFrame(pa.RecordBatch.from_pylist([], schema=feature_schema)).schema
    targets = PTFrame(pa.RecordBatch.from_pylist([], schema=target_schema)).schema
    return _FittedSnapshot(backend, features, targets,
                           _output_schema(targets, empirical=not direct_mean),
                           direct_mean, feature_schema, target_schema)


@dataclass(frozen=True)
class _FittedSnapshot:
    backend: object
    features: Mapping
    targets: Mapping
    outputs: Mapping
    direct_mean: bool
    feature_schema: pa.Schema
    target_schema: pa.Schema

    def __reduce__(self):
        return (_restore_snapshot, (self.backend, self.feature_schema,
                                    self.target_schema, self.direct_mean))

    def predict(self, query):
        _require_frame(query, "query")
        keys, supplied = _query_keys(query)
        if supplied:
            query = query.select([name for name in query.column_names if name != "query_id"])
        query = _align(query, self.features, "query")
        query._validate_scalar_schema()
        return Distribution._defer(self, query, keys, supplied)


class BasePartitionEstimator(BaseEstimator):
    """Base class for native estimators of conditional outcome distributions."""

    _tags = {
        "capability:multioutput": False,
        "capability:sample_weights": False,
        "capability:external_validation": False,
        "capability:unconditional": True,
        "capability:missing_features": True,
        "distribution:reference": "product",
    }

    @property
    def capabilities(self):
        """Rust-declared target domains and observation forms, available before fitting."""
        return self._native_estimator.capabilities

    def supports(self, form):
        """Return whether the estimator accepts this outcome form."""
        return self._native_estimator.supports(form)

    @property
    def feature_schema_(self):
        """Read-only fitted input fields in training order."""
        self.check_is_fitted()
        return self._snapshot.features

    @property
    def target_schema_(self):
        """Read-only fitted target observations in training order."""
        self.check_is_fitted()
        return self._snapshot.targets

    @classmethod
    def _validate_outcomes(cls, frame, *, role="target"):
        cls._native_estimator._validate_outcomes(frame, role=role)

    def _fit_frames(self, X, Y, *, X_val=None, Y_val=None, **fit_args):
        _require_frame(X, "X")
        _require_frame(Y, "Y")
        self._validate_outcomes(Y)
        if len(X) != len(Y):
            raise ValueError("X and Y must have the same row count")
        for name in X.column_names + Y.column_names:
            if name.startswith(TARGET_PREFIX):
                raise ValueError(f"Field {name!r} starts with reserved prefix {TARGET_PREFIX!r}")
        if "query_id" in X.column_names:
            raise ValueError("query_id is reserved for query keys")
        for name in Y.column_names:
            if name in ("query_id", "draw"):
                raise ValueError(f"{name} is reserved for prediction results")
        if (X_val is None) != (Y_val is None):
            raise ValueError("X_val and Y_val must be supplied together")
        params = self.get_params(deep=False)
        for name in ("max_depth", "max_leaves"):
            if params.get(name) is None:
                params.pop(name, None)
        if X_val is not None:
            _require_frame(X_val, "X_val")
            _require_frame(Y_val, "Y_val")
            self._validate_outcomes(Y_val, role="validation target")
            if len(X_val) != len(Y_val):
                raise ValueError("X_val and Y_val must have the same row count")
            fit_args["X_val"] = _align(X_val, X.schema, "X_val")
            fit_args["y_val"] = _align(Y_val, Y.schema, "Y_val", outcome=True)
            params["validation_fraction"] = 0.
        backend = self._native_estimator(**params)
        backend.fit(X, Y, **fit_args)
        empirical = self.get_class_tag("distribution:reference") == "empirical"
        self._snapshot = _FittedSnapshot(
            backend, X.schema, Y.schema, _output_schema(Y.schema, empirical),
            direct_mean=not empirical,
            feature_schema=X.to_arrow().schema, target_schema=Y.to_arrow().schema,
        )
        self._is_fitted = True
        return self

    def predict(self, query: PTFrame) -> Distribution:
        """Validate the query and return one lazy joint distribution per row."""
        self.check_is_fitted()
        return self._snapshot.predict(query)


class _WeightedEstimator(BasePartitionEstimator):
    _tags = {"capability:multioutput": True, "capability:sample_weights": True}

    def fit(self, X: PTFrame, Y: PTFrame, *, sample_weights=None) -> Self:
        """Fit paired feature and outcome frames with optional row weights."""
        return self._fit_frames(X, Y, sample_weights=sample_weights)
