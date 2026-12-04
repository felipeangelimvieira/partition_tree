"""Reference populations for prediction with a subset of named features."""

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa


def _column_names(frame, name):
    if not isinstance(frame, (pd.DataFrame, pl.DataFrame)):
        raise TypeError(f"{name} must be a DataFrame with named columns")
    names = list(frame.columns)
    if len(set(names)) != len(names) or not all(isinstance(col, str) for col in names):
        raise ValueError(f"{name} must have unique string column names")
    return names


def _matching_frames(X, reference):
    if isinstance(X, pl.DataFrame) and isinstance(reference, pl.DataFrame):
        return X, reference
    observed = _column_names(X, "X")
    population = set(_column_names(reference, "reference"))
    query_keys, reference_keys = [], []
    for name in observed:
        if name not in population:
            raise ValueError(f"unknown reference feature {name!r}")
        query, donor = X[name], reference[name]
        try:
            q = query if isinstance(query, pl.Series) else pl.from_pandas(query)
            r = donor if isinstance(donor, pl.Series) else pl.from_pandas(donor)
        except (pa.ArrowInvalid, TypeError):
            # Heterogeneous pandas labels have no Arrow dtype. Encode the pair together.
            labels = pd.Series([*query, *donor], dtype=object)
            codes, _ = pd.factorize(labels)
            q, r = pl.Series(name, codes[: len(X)]), pl.Series(name, codes[len(X) :])
        query_keys.append(q)
        reference_keys.append(r)
    # Only names are needed for omitted features. Keep scoring on the original rows.
    omitted = population.difference(observed)
    if omitted:
        nulls = pl.repeat(None, len(reference), dtype=pl.Null, eager=True)
        reference_keys.extend(nulls.alias(name) for name in omitted)
    query_frame = (
        pl.DataFrame(query_keys) if query_keys else pl.DataFrame([{}] * len(X))
    )
    reference_frame = (
        pl.DataFrame(reference_keys)
        if reference_keys
        else pl.DataFrame([{}] * len(reference))
    )
    return query_frame, reference_frame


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
    if isinstance(reference, pd.DataFrame):
        full = reference.iloc[selected]
    else:
        full = reference[selected].to_pandas(types_mapper=_pandas_feature_dtype)
    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(observed.height)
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
    return frame if list(frame.columns) == names else frame.loc[:, names]


class ReferenceClassifierMixin:
    def _native_feature_names(self):
        backend = getattr(self, getattr(self, "_artifact_backend", "partition_tree_"))
        return backend.fitted_feature_names()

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
        return self.partition_tree_.predict_distribution(self._features(full))

    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Return conditional laws averaged within matching reference groups."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self)
        full, groups, query_groups, _ = prepare_reference(
            X, over, reference, reference_sample_weights
        )
        full = ordered_reference(full, getattr(self, "feature_names_in_", None))
        return self._reference_law(full).weighted_mixture(groups, query_groups)
