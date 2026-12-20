"""Reference populations for prediction with a subset of named features."""

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from partitiontree import PTFrame


def _column_names(frame, name):
    if not isinstance(frame, (pd.DataFrame, pl.DataFrame, PTFrame)):
        raise TypeError(f"{name} must be a DataFrame with named columns")
    names = list(frame.columns)
    if len(set(names)) != len(names) or not all(isinstance(col, str) for col in names):
        raise ValueError(f"{name} must have unique string column names")
    return names


def _matching_frames(X, reference):
    if isinstance(X, (pl.DataFrame, PTFrame)) and isinstance(reference, (pl.DataFrame, PTFrame)):
        return X, reference
    observed = _column_names(X, "X")
    population = _column_names(reference, "reference")
    for name in observed:
        if name not in population:
            raise ValueError(f"unknown reference feature {name!r}")

    query = X
    donor = reference
    if isinstance(reference, pd.DataFrame):
        # Omitted fields participate in schema checks only.
        donor = reference.copy(deep=False)
        for name in reference.columns.difference(observed):
            donor[name] = pd.arrays.ArrowExtensionArray(pa.nulls(len(reference)))

    try:
        return PTFrame(query), PTFrame(donor)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        # Heterogeneous pandas labels need joint encoding to preserve label identity.
        query = (
            X.copy(deep=False) if isinstance(X, pd.DataFrame)
            else PTFrame(X).to_arrow()
        )
        if not isinstance(donor, pd.DataFrame):
            donor = PTFrame(donor).to_arrow()
        for name in observed:
            if _mixed_labels(query, name) or _mixed_labels(donor, name):
                labels = pd.Series(query[name].tolist() + donor[name].tolist(), dtype=object)
                codes, _ = pd.factorize(labels)
                query = _with_codes(query, name, codes[: len(X)])
                donor = _with_codes(donor, name, codes[len(X) :])
        return PTFrame(query), PTFrame(donor)


def _mixed_labels(frame, name):
    if isinstance(frame, pd.DataFrame):
        column = frame[name]
        if column.dtype == object or isinstance(column.dtype, pd.CategoricalDtype):
            try:
                pa.array(column)
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                return True
    return False


def _with_codes(frame, name, codes):
    if isinstance(frame, pd.DataFrame):
        frame[name] = codes
        return frame
    return frame.set_column(frame.schema.get_field_index(name), name, pa.array(codes))


def _pandas_feature_dtype(dtype):
    if pa.types.is_integer(dtype) or pa.types.is_boolean(dtype):
        return pd.ArrowDtype(dtype)  # Preserve nullable booleans and exact integers.
    if (
        pa.types.is_dictionary(dtype)
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
    ):
        return pd.StringDtype()
    return None


def prepare_reference(X, over, reference, reference_sample_weights):
    """Select matching full rows and preserve their original adapter inputs."""
    from pyo3_partition_tree.pyo3_partition_tree import _marginal_reference

    if isinstance(over, str):
        raise TypeError("over must be a sequence of feature names")
    observed, population = _matching_frames(X, reference)
    if reference_sample_weights is not None:
        weights = np.asarray(reference_sample_weights)
        if weights.ndim != 1:
            raise ValueError(
                "reference_sample_weights must be a one-dimensional vector"
            )
        reference_sample_weights = weights.tolist()
    selected, groups, query_groups = _marginal_reference(
        observed, list(over), population, reference_sample_weights
    )
    if isinstance(reference, PTFrame):
        full = reference.take(selected)
    elif isinstance(reference, pd.DataFrame):
        full = reference.iloc[selected]
    else:
        full = reference[selected].to_pandas(types_mapper=_pandas_feature_dtype)
    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(X))
    return full, groups, query_groups, index


def ordered_reference(frame, names):
    """Present a complete named reference in the estimator's fitted order."""
    if names is None:
        return frame
    names = list(names)
    if set(frame.columns) != set(names):
        raise ValueError(
            f"reference must contain the fitted features {names!r}, got {list(frame.columns)!r}"
        )
    if list(frame.columns) == names:
        return frame
    return frame.select(names) if isinstance(frame, PTFrame) else frame.loc[:, names]


class ReferenceClassifierMixin:
    def _native_feature_names(self):
        from partitiontree._adapter import feature_fields

        return list(feature_fields(self))

    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Average full class probabilities for matching rows of the weighted reference."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self)
        full, groups, query_groups, index = prepare_reference(
            X, over, reference, reference_sample_weights
        )
        names = getattr(self, "feature_names_in_", None)
        if names is None:
            names = self._native_feature_names()
        full = ordered_reference(full, names)
        if not len(index):
            return pd.DataFrame(index=index, columns=self.classes_, dtype=float)
        probabilities = self.predict_proba(full)
        mixtures = np.empty((len(groups), len(self.classes_)))
        for i, group in enumerate(groups):
            positions, weights = zip(*group)
            mixtures[i] = np.average(
                probabilities[list(positions)], axis=0, weights=weights
            )
        return pd.DataFrame(mixtures[query_groups], index=index, columns=self.classes_)


class ReferenceRegressorMixin:
    def _reference_law(self, full):
        from partitiontree._adapter import public_distributions
        from partitiontree.core._operations import conditional_batch

        return public_distributions(self, conditional_batch(self.core_, self._features(full)))

    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Return conditional laws averaged within matching reference groups."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self)
        full, groups, query_groups, _ = prepare_reference(
            X, over, reference, reference_sample_weights
        )
        full = ordered_reference(full, getattr(self, "feature_names_in_", None))
        return self._reference_law(full).weighted_mixture(groups, query_groups)
