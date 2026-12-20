"""Shared parameter resolution and fitted feature preparation for adapters."""
from contextlib import contextmanager

import numpy as np

from partitiontree import Domain, PTFrame
from partitiontree.core import BasePartitionEstimator
from partitiontree.core._operations import _call_with_pyo3_panic_translation
from partitiontree._sample_sizes import resolve_sample_size, resolve_split_limit


@contextmanager
def fit_transaction(adapter):
    """Restore framework metadata as well as the fitted model after a failed fit."""
    previous = adapter.__dict__.copy()
    try:
        yield
    except BaseException:
        adapter.__dict__.clear()
        adapter.__dict__.update(previous)
        raise


def make_core(adapter, n_rows: int, *, weight_sum: float | None = None) -> BasePartitionEstimator:
    params = adapter.get_params(deep=False).copy()
    params.pop("dtype_overrides", None)
    params["seed"] = params.pop("random_state")
    for name in ("min_samples_xy", "min_samples_x", "min_samples_y", "min_samples_split"):
        if name in params:
            params[name] = resolve_sample_size(params[name], n_rows, name)
    if "row_subsampling_per_tree" in params:
        params["row_subsampling_per_tree"] = resolve_sample_size(
            params["row_subsampling_per_tree"], n_rows, "row_subsampling_per_tree", fraction=True
        )
    for name in ("max_x_splits", "max_y_splits"):
        if name in params:
            params[name] = resolve_split_limit(params[name], n_rows if weight_sum is None else weight_sum, name)
    for name, unlimited in (("max_depth", int(1e6)), ("max_leaves", np.iinfo(np.uintp).max)):
        if name in params and params[name] is None:
            params[name] = unlimited
    return adapter._core_type(**params)


def _query_domains(frame, fitted_fields):
    declarations = {}
    batch = None
    for name, other in frame.schema.items():
        if name not in fitted_fields:
            continue
        field = fitted_fields[name]
        if (field.domain.kind, field.resolution, field.observation) != (
            other.domain.kind, other.resolution, other.observation
        ):
            if batch is None:
                batch = frame.to_arrow()
            metadata = batch.schema.field(name).metadata or {}
            if b"pt.logical_dtype" in metadata or other.observation != "point":
                raise ValueError(f"query field {name!r} has an incompatible domain or observation")
            declarations[name] = (
                Domain.quantized_continuous(field.resolution)
                if field.resolution is not None else field.domain
            )
    return declarations


def prepare_query(frame, fitted_fields):
    domains = _query_domains(frame, fitted_fields)
    return PTFrame(frame.to_arrow(), schema=domains) if domains else frame


def _aliases(names, reserved):
    """Keep adapter column labels distinct from native distribution result keys."""
    aliases = {}
    for name in names:
        if name in reserved:
            alias = "_" + name
            while alias in names:
                alias = "_" + alias
            aliases[name] = alias
    return aliases


def _rename(frame, aliases):
    for name, alias in aliases.items():
        if name in frame.columns:
            frame = frame.rename(name, alias)
    return frame


def training_frames(adapter, features, targets, target_names):
    """Bind public labels and store only the renames needed at prediction."""
    names = list(map(str, target_names))
    adapter._feature_aliases = _aliases(features.columns, {"query_id"})
    adapter._target_aliases = _aliases(names, {"query_id", "draw"})
    for prepared, name in zip(targets.columns, names, strict=True):
        if prepared != name:
            targets = targets.rename(prepared, name)
    return _rename(features, adapter._feature_aliases), _rename(targets, adapter._target_aliases)


def feature_fields(adapter):
    fields = adapter.core_.feature_schema_
    if not adapter._feature_aliases:
        return fields
    public = {alias: name for name, alias in adapter._feature_aliases.items()}
    return {public.get(name, name): field for name, field in fields.items()}


def query_frame(adapter, features):
    for alias in adapter._feature_aliases.values():
        if alias in features.columns:
            raise ValueError(f"Unknown fitted feature {alias!r}")
    features = prepare_query(features, feature_fields(adapter))
    return _rename(features, adapter._feature_aliases)


def marginal_features(adapter, X, over):
    """Check public names before translating reserved result keys."""
    if isinstance(over, str):
        raise TypeError("over must be a sequence of feature names")
    over = list(over)
    aliases = adapter._feature_aliases
    if aliases and set(aliases.values()).intersection(over):
        raise ValueError("over must contain fitted features")
    if isinstance(X, PTFrame):
        # Reference matching uses the original label types, before any recoding.
        _query_domains(X, feature_fields(adapter))
    return over


def mean_frame(core, features):
    """Select outcomes in fitted order without the native row key."""
    prediction = core.predict(features)
    means = _call_with_pyo3_panic_translation(prediction.mean)
    return means.select(list(core.target_schema_))
