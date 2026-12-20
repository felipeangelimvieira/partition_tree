"""Shared parameter resolution and fitted feature preparation for adapters."""
from contextlib import contextmanager
import sys

import numpy as np

from partitiontree import Domain, PTFrame, core
from partitiontree.core import BasePartitionEstimator, _operations as operations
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


def make_core(
    adapter, n_rows: int, *, weight_sum: float | None = None, external_validation: bool = False
) -> BasePartitionEstimator:
    balancing = adapter._core_type in (core.BalancingPartitionTree, core.BalancingPartitionForest)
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
    if adapter._core_type is core.FlowPartitionTree:
        params["validation_fraction"] = 0.0 if external_validation else resolve_sample_size(
            params["validation_fraction"], n_rows, "validation_fraction", fraction=True
        )
    else:
        for name in ("max_x_splits", "max_y_splits"):
            params[name] = resolve_split_limit(
                params[name], n_rows if weight_sum is None else weight_sum, name
            )
        if params["max_leaves"] is None and not balancing:
            params["max_leaves"] = np.iinfo(np.uintp).max
    if params["max_depth"] is None:
        params["max_depth"] = sys.maxsize if balancing else int(1e6)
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
        if alias in frame.columns:
            raise ValueError(f"Expected fitted field {name!r}, received {alias!r}")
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


def fit_flow(adapter, X, y, X_val, y_val, dtype_overrides):
    from pyo3_partition_tree import TARGET_PREFIX
    from partitiontree.utils import (
        _prepare_regression_training_data, _prepare_regression_validation_data,
        _target_override_names,
    )

    features, targets, columns, categories = _prepare_regression_training_data(
        X, y, dtype_overrides
    )
    names = _target_override_names(y, columns)
    features, targets = training_frames(adapter, features, targets, names)
    validation = {}
    if X_val is not None or y_val is not None:
        if isinstance(y_val, PTFrame):
            y_val = _rename(y_val, adapter._target_aliases)
        vx, vy = _prepare_regression_validation_data(X_val, y_val, targets, categories)
        vx = prepare_query(_rename(vx, adapter._feature_aliases), features.schema)
        validation = {"X_val": vx, "Y_val": vy}
    candidate = make_core(adapter, features.height, external_validation=bool(validation))
    _call_with_pyo3_panic_translation(candidate.fit, features, targets, **validation)
    adapter.core_ = candidate
    adapter._y_columns = columns
    adapter._categorical_metadata = categories
    adapter._public_target_names = {
        key: public for native, public in zip(targets.columns, names, strict=True)
        for key in (native, TARGET_PREFIX + native)
    }
    adapter._refresh_diagnostics()
    return adapter


class FlowAdapterMixin:
    """Shared fitted diagnostics and paired scores for Flow regressors."""

    def _refresh_diagnostics(self):
        for name in ("quantized_resolution_", "quantized_domain_indices_", "domain_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(operations.flow_diagnostics(self.core_))

    def __getstate__(self):
        state = super().__getstate__().copy()
        # Per-round histories are already in the production model artifact.
        for key in ("learning_rates_", "split_counts_", "validation_losses_"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        restore = getattr(super(), "__setstate__", None)
        if restore is None:
            self.__dict__.update(state)
        else:
            restore(state)
        if hasattr(self, "core_"):
            self._refresh_diagnostics()

    def _predict_paired(self, X, values, operation):
        features = self._features(X)
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != len(features):
            raise ValueError(
                f"Flow requires one value per query row, got {len(features)} rows and shape {values.shape}"
            )
        return operation(self.core_, features, values.tolist())

    def predict_log_prob(self, X, y):
        """Return the paired log probability mass or density."""
        return self._predict_paired(X, y, operations.flow_log_prob)

    def predict_pdf(self, X, y):
        """Return the paired conditional density."""
        return self._predict_paired(X, y, operations.flow_pdf)

    def predict_pmf(self, X, y):
        """Return the paired conditional probability mass."""
        return self._predict_paired(X, y, operations.flow_pmf)


def public_distributions(adapter, native):
    if not adapter._target_aliases:
        return native
    from partitiontree._distribution import AliasedDistributions

    return AliasedDistributions(native, aliases=adapter._target_aliases)


def public_leaf_info(adapter):
    from pyo3_partition_tree import TARGET_PREFIX

    leaves = operations.leaf_info(adapter.core_)
    if not adapter._feature_aliases and not adapter._target_aliases:
        return leaves
    names = {alias: name for name, alias in adapter._feature_aliases.items()}
    names.update({TARGET_PREFIX + alias: TARGET_PREFIX + name
                  for name, alias in adapter._target_aliases.items()})
    for leaf in leaves:
        leaf["partitions"] = {names.get(name, name): value
                              for name, value in leaf["partitions"].items()}
    return leaves
