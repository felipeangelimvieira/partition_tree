from decimal import Decimal, InvalidOperation
from math import gcd
from collections.abc import Mapping
from typing import List, Optional, Tuple

from partitiontree import PTFrame, TARGET_COLUMN, TARGET_PREFIX
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc


_AUTO_DTYPE_OVERRIDE = "auto"
_MAX_AUTO_QUANTIZED_DECIMALS = 9


def _validate_flow_dtype_overrides(overrides):
    if overrides is None or (isinstance(overrides, str) and overrides == _AUTO_DTYPE_OVERRIDE):
        return
    from partitiontree import Domain

    if not isinstance(overrides, Mapping) or any(
        not isinstance(name, str)
        or (domain != _AUTO_DTYPE_OVERRIDE and not isinstance(domain, Domain))
        for name, domain in overrides.items()
    ):
        raise ValueError(
            "FlowPartitionTreeRegressor requires explicit Domain dtype_overrides "
            "with string column names, or 'auto'."
        )


def _validate_flow_dtype_override_name_collisions(dtype_overrides, X, y):
    """Reject Flow overrides ambiguous between named features and targets."""
    if not isinstance(dtype_overrides, Mapping) or not isinstance(X, (pd.DataFrame, PTFrame)):
        return

    shared_names = set(map(str, X.columns)) & set(map(str, y.column_names if isinstance(y, PTFrame) else _target_override_names(y, ())))
    override_names = {column for column in dtype_overrides if isinstance(column, str)}
    ambiguous_names = sorted(shared_names & override_names)
    if ambiguous_names:
        column = ambiguous_names[0]
        raise ValueError(
            f"dtype_overrides['{column}'] refers to both a feature and target; "
            "rename or disambiguate one column"
        )


def _validate_flow_resolved_dtype_overrides(resolved, features, targets):
    """Reject Flow overrides outside one unambiguous prepared namespace."""
    if resolved is None:
        return

    override_names = set(resolved)
    feature_names = set(features.columns)
    target_names = set(targets.columns)

    ambiguous_names = sorted(override_names & feature_names & target_names)
    if ambiguous_names:
        column = ambiguous_names[0]
        raise ValueError(
            f"dtype_overrides['{column}'] resolves to both a feature and target"
        )

    prepared_targets = {name if name.startswith(TARGET_PREFIX) else TARGET_PREFIX + name for name in target_names}
    unknown_names = sorted(override_names - feature_names - target_names - prepared_targets)
    if unknown_names:
        column = unknown_names[0]
        raise ValueError(
            f"dtype_overrides['{column}'] refers to an unknown prepared column"
        )


def _is_pyo3_panic_exception(exc: BaseException) -> bool:
    exc_type = type(exc)
    return (
        exc_type.__module__ == "pyo3_runtime"
        and exc_type.__name__ == "PanicException"
    )


def _call_with_pyo3_panic_translation(callable_, *args, **kwargs):
    try:
        return callable_(*args, **kwargs)
    except BaseException as exc:
        if _is_pyo3_panic_exception(exc):
            raise ValueError(f"Rust backend panicked: {exc}") from exc
        raise


def _preprocess_X(X, categorical_metadata=None):
    """Preprocess feature matrix X.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input features.

    Returns
    -------
    X : pd.DataFrame
        Preprocessed feature matrix.
    """
    # Handle various input types
    if hasattr(X, "copy"):
        X = X.copy()

    # Check for sparse matrices and reject them with proper error message
    from scipy import sparse

    if sparse.issparse(X):
        raise ValueError(
            "Sparse input is not supported. Please convert to dense array using .toarray()"
        )

    # Check if X is an object array containing sparse matrices
    if isinstance(X, np.ndarray) and X.dtype == object and X.size > 0:
        first_element = X.flat[0] if X.size > 0 else None
        if sparse.issparse(first_element):
            raise ValueError(
                "Sparse input is not supported. Please convert to dense array using .toarray()"
            )

    if not isinstance(X, pd.DataFrame):
        # Convert to numpy array first to handle lists and other types
        X = np.asarray(X)
        # Handle 1D arrays by reshaping them
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        # Make sure we have a valid 2D array
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got {X.ndim}D array instead")
        if X.shape[1] == 0:
            raise ValueError(
                f"0 feature(s) (shape={X.shape}) while a minimum of 1 is required."
            )
        X = pd.DataFrame(X, columns=[f"{i}" for i in range(X.shape[1])])

    for col in X.columns:
        if (
            str(col) not in (categorical_metadata or {})
            and pd.api.types.is_bool_dtype(X[col])
            and not isinstance(X[col].dtype, pd.CategoricalDtype)
        ):
            X[col] = X[col].astype(float)
        if str(col) in (categorical_metadata or {}) or not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.Categorical(X[col]).rename_categories(str)

    X.columns = [str(col) for col in X.columns]
    return X


def _preprocess_y(y, categorical_targets=None):
    """Preprocess target variable y.

    Parameters
    ----------
    y : array-like, shape (n_samples,) or (n_samples, n_outputs)
        Target values.
    categorical_targets : list of str, optional
        List of target column names that should be treated as categorical.

    Returns
    -------
    y : pd.DataFrame
        Preprocessed target matrix.
    categorical_targets : list of str or None
        Updated categorical target column names.
    """
    if y is None:
        raise ValueError("y cannot be None for supervised learning")

    if hasattr(y, "copy"):
        y = y.copy()

    if not isinstance(y, pd.DataFrame):
        y = np.asarray(y)
        # Handle various y shapes
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        y = pd.DataFrame(y, columns=[TARGET_COLUMN])

    y.columns = [TARGET_PREFIX + str(col) for col in y.columns]
    if categorical_targets is not None:
        categorical_targets = [TARGET_PREFIX + str(col) for col in categorical_targets]

    if categorical_targets is not None:
        for col in categorical_targets:
            if col in y.columns:
                y[col] = pd.Categorical(y[col])

    y.columns = [str(col) for col in y.columns]
    return y, categorical_targets


def _feature_domains(features, overrides):
    """Framework numeric features default to a continuous domain."""
    from partitiontree import Domain

    defaults = {
        field.name: Domain.continuous()
        for field in features.to_arrow().schema
        if pa.types.is_integer(field.type) and field.name not in (overrides or {})
    }
    return {**defaults, **(overrides or {})} if defaults else overrides


def _scalar_target_batch(frame):
    """Check estimator semantics before a framework extracts unannotated labels."""
    frame._validate_scalar_schema()
    return frame.to_arrow()


def _coerce_target_dataframe(y, default_column: str = TARGET_COLUMN) -> pd.DataFrame:
    if isinstance(y, PTFrame):
        return _scalar_target_batch(y).to_pandas()
    if isinstance(y, pd.DataFrame):
        return y.copy()
    if isinstance(y, pd.Series):
        return y.to_frame(default_column)
    y = np.asarray(y)
    if y.ndim == 1:
        return pd.DataFrame(y, columns=[default_column])
    return pd.DataFrame(
        y, columns=[f"{default_column}_{i}" for i in range(y.shape[1])]
    )


def _target_override_names(y, prepared_names):
    if isinstance(y, pd.DataFrame):
        return y.columns
    if isinstance(y, pd.Series) and y.name is not None:
        return [y.name]
    return prepared_names


def _decimal_from_float(value: float) -> Decimal:
    try:
        return Decimal(str(float(value)))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(
            f"Could not interpret {value!r} as a finite decimal value"
        ) from exc


def _infer_quantized_resolution(series: pd.Series | np.ndarray) -> Optional[float]:
    values = np.asarray(series, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None

    decimals = [_decimal_from_float(value) for value in np.unique(values)]
    max_scale = max(
        max(-decimal.normalize().as_tuple().exponent, 0) for decimal in decimals
    )
    if max_scale > _MAX_AUTO_QUANTIZED_DECIMALS:
        return None

    scale_factor = Decimal(10) ** max_scale
    scaled_values = [
        int((decimal * scale_factor).to_integral_value()) for decimal in decimals
    ]

    quanta = []
    for scaled in scaled_values:
        if scaled != 0:
            quanta.append(abs(scaled))

    unique_scaled = sorted(set(scaled_values))
    quanta.extend(
        abs(right - left)
        for left, right in zip(unique_scaled, unique_scaled[1:])
        if right != left
    )
    quanta = [quantum for quantum in quanta if quantum > 0]
    if not quanta:
        return None

    gcd_scaled = quanta[0]
    for quantum in quanta[1:]:
        gcd_scaled = gcd(gcd_scaled, quantum)

    if gcd_scaled <= 0:
        return None

    resolution = float(Decimal(gcd_scaled) / scale_factor)
    if resolution <= 0.0 or not np.isfinite(resolution):
        return None

    max_abs_value = np.max(np.abs(values))
    if max_abs_value / resolution > np.iinfo(np.int64).max:
        return None

    scaled = values / resolution
    rounded = np.round(scaled)
    tolerance = np.maximum(np.abs(scaled), 1.0) * 1e-9
    if not np.all(np.abs(scaled - rounded) <= tolerance):
        return None

    return resolution


def _auto_dtype_override(series, *, outcome):
    """Resolve a numeric training column and leave categorical columns alone."""
    if isinstance(series, pl.Series):
        if not series.dtype.is_numeric():
            return None
        values = series.cast(pl.Float64).to_numpy()
    else:
        dtype = series.dtype
        if not (
            pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
        ):
            return None
        values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    from partitiontree import Domain

    resolution = _infer_quantized_resolution(values)
    if outcome:
        return Domain.infer_quantized_continuous(
            values[np.isfinite(values)].tolist(), resolution
        )
    if resolution is None:
        return Domain.continuous()
    return Domain.quantized_continuous(resolution)


def _resolve_dtype_overrides(
    dtype_overrides, features, targets, target_input_names, *, categorical_target=False
):
    if dtype_overrides is None:
        return None

    if isinstance(dtype_overrides, str):
        if dtype_overrides != _AUTO_DTYPE_OVERRIDE:
            raise ValueError("dtype_overrides must be None, a mapping, or 'auto'")
        if categorical_target:
            return {}
        dtype_overrides = {
            column: _AUTO_DTYPE_OVERRIDE for column in targets.columns
        }
    elif not isinstance(dtype_overrides, Mapping):
        raise ValueError("dtype_overrides must be None, a mapping, or 'auto'")

    resolved = {}
    target_name_map = dict(
        zip(map(str, target_input_names), targets.columns, strict=True)
    )

    for column, override in dtype_overrides.items():
        column = str(column)
        if column not in features.columns and column not in targets.columns:
            column = target_name_map.get(column, column)
        if override == _AUTO_DTYPE_OVERRIDE:
            if column in targets.columns:
                if categorical_target:
                    continue
                series = (targets.to_arrow()[column].to_pandas()
                          if isinstance(targets, PTFrame) else targets[column])
                override = _auto_dtype_override(series, outcome=True)
            elif column in features.columns:
                series = (features.to_arrow()[column].to_pandas()
                          if isinstance(features, PTFrame) else features[column])
                override = _auto_dtype_override(series, outcome=False)
            else:
                raise ValueError(
                    f"dtype_overrides['{column}'] refers to an unknown prepared column"
                )
            if override is None:
                continue
        resolved[column] = override

    return resolved


def _feature_frame(data, metadata=None):
    if isinstance(data, PTFrame):
        return data
    prepared = _preprocess_X(data, metadata)
    return PTFrame(prepared)


def _prepare_regression_training_data(X, y, dtype_overrides=None):
    X = _named_features(X)
    if isinstance(y, PTFrame):
        y_columns = y.column_names
        targets = y
        y_df = y
        target_input_names = y_columns
        batch = y.to_arrow()
        for field, column in zip(batch.schema, batch.columns, strict=True):
            if pa.types.is_floating(field.type) or pa.types.is_integer(field.type):
                bounds = pc.min_max(column.cast(pa.float32()) if pa.types.is_float16(field.type) else column).as_py()
                if bounds["min"] is not None and bounds["min"] == bounds["max"]:
                    raise ValueError(f"Training outcome column {field.name!r} is constant. Expected at least two distinct values.")
    else:
        y_df = _coerce_target_dataframe(y)
        y_columns = y_df.columns.to_list()
        target_input_names = _target_override_names(y, y_columns)
        y_df, _ = _preprocess_y(y_df)
        y_df = y_df.astype(float)
        targets = PTFrame(y_df)
        for name, (_, values) in zip(target_input_names, y_df.items(), strict=True):
            if values.nunique(dropna=True) == 1:
                raise ValueError(f"Training outcome column {name!r} is constant. Expected at least two distinct values.")

    if isinstance(X, PTFrame):
        features = X
        prepared = X
        categories = {}
    else:
        data = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        prepared = _preprocess_X(data)
        categories = {key: values.cat.categories.tolist() for key, values in prepared.items()
                      if isinstance(values.dtype, pd.CategoricalDtype)}
        features = PTFrame(prepared)

    resolved = _resolve_dtype_overrides(dtype_overrides, prepared, y_df, target_input_names)
    if not isinstance(X, PTFrame):
        resolved = _feature_domains(features, resolved)
    if isinstance(y, PTFrame) and resolved:
        resolved = {(TARGET_PREFIX + name if name in y_columns and not name.startswith(TARGET_PREFIX) else name): value
                    for name, value in resolved.items()}
    return features, targets, y_columns, categories, resolved


def _named_features(X):
    """Preserve Polars column names and nulls through the pandas adapters."""
    if not isinstance(X, pl.DataFrame):
        return X if hasattr(X, "shape") else np.asarray(X)
    if X.width:
        return X.to_pandas(use_pyarrow_extension_array=True)
    return pd.DataFrame(index=pd.RangeIndex(X.height))


def _in_fitted_column_order(X, estimator):
    """Align a complete named input before the framework checks its schema."""
    X = _named_features(X)
    fitted = getattr(estimator, "feature_names_in_", None)
    if isinstance(X, PTFrame) and fitted is not None and set(X.columns) == set(fitted):
        return X if X.columns == list(fitted) else X.select(list(fitted))
    if isinstance(X, pd.DataFrame) and fitted is not None:
        if X.columns.is_unique and set(X.columns) == set(fitted):
            return X if X.columns.equals(pd.Index(fitted)) else X.loc[:, fitted]
    return X


def _prepare_marginal_features(X, over, metadata, prepare_features):
    """Encode exactly the observed columns, preserving the number of query rows."""
    if isinstance(over, str):
        raise TypeError("over must be a sequence of feature names")
    over = list(over)
    if isinstance(X, PTFrame):
        return X, pd.RangeIndex(len(X)), over
    X = _named_features(X)
    if over and not isinstance(X, pd.DataFrame):
        raise TypeError("partial queries require a DataFrame with named observed columns")
    if isinstance(X, pd.DataFrame):
        names = list(map(str, X.columns))
        if len(set(names)) != len(names):
            raise ValueError("observed feature names must be unique")
        if not names:
            return PTFrame(X), X.index, over
        metadata = {name: values for name, values in (metadata or {}).items() if name in names}
    features = prepare_features(X, metadata)
    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(features.height)
    return features, index, over


def _prepare_regression_validation_data(X, y, y_columns, categorical_metadata):
    """Prepare a holdout using training column names and feature categories."""
    if X is None or y is None:
        raise ValueError("X_val and y_val must both be provided")
    if isinstance(y, PTFrame):
        if list(y.columns) != list(y_columns):
            raise ValueError(f"validation target columns must match training columns {list(y_columns)!r}")
        return _prepare_regression_features(X, categorical_metadata), y
    y_df = _coerce_target_dataframe(y)
    if len(y_df.columns) != len(y_columns):
        raise ValueError(f"y_val must have {len(y_columns)} target column(s)")
    y_df.columns = y_columns
    return (
        _prepare_regression_features(X, categorical_metadata),
        PTFrame(y_df.astype(float)),
    )


def _prepare_regression_features(X, categorical_metadata=None):
    X = _named_features(X)
    if not isinstance(X, (PTFrame, pd.DataFrame)):
        X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    return _feature_frame(X, categorical_metadata)


def _coerce_density_treatment_dataframe(t) -> pd.DataFrame:
    """Return treatment data with Boolean coordinates encoded as categories."""
    if isinstance(t, pd.DataFrame):
        t_df = t.copy(deep=False)
    elif isinstance(t, pd.Series):
        t_df = t.to_frame()
    else:
        values = np.asarray(t)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2:
            raise ValueError(f"Expected 2D treatment data, got {values.ndim}D array")
        t_df = pd.DataFrame(values)

    t_df.columns = [str(column) for column in t_df.columns]
    for column in t_df.columns:
        dtype = t_df[column].dtype
        if pd.api.types.is_bool_dtype(dtype) or (
            isinstance(dtype, pd.CategoricalDtype)
            and pd.api.types.is_bool_dtype(dtype.categories.dtype)
        ):
            t_df[column] = pd.Categorical(t_df[column])
    return t_df


def _density_frame(
    df: pd.DataFrame,
    categories_map: Optional[dict] = None,
):
    """Construct a native frame while retaining fitted category labels."""
    if isinstance(df, PTFrame):
        if categories_map is None:
            categories_map = {}
            batch = df.to_arrow()
            for field, column in zip(batch.schema, batch.columns):
                if pa.types.is_dictionary(field.type):
                    categories_map[field.name] = [v for v in column.dictionary.to_pylist() if v is not None]
                elif pa.types.is_boolean(field.type):
                    categories_map[field.name] = [False, True]
        return df, categories_map
    prepared = df.copy(deep=False)
    prepared.columns = [str(column) for column in prepared.columns]

    if categories_map is None:
        categories_map = {}
        categorical_columns = [
            column
            for column in prepared.columns
            if isinstance(prepared[column].dtype, pd.CategoricalDtype)
            or not pd.api.types.is_numeric_dtype(prepared[column])
        ]
        for column in categorical_columns:
            categorical = pd.Categorical(prepared[column])
            prepared[column] = categorical
            categories_map[column] = categorical.categories.to_list()
    else:
        categories_map = dict(categories_map)
        missing_columns = sorted(set(categories_map) - set(prepared.columns))
        if missing_columns:
            raise ValueError(
                "Missing expected categorical columns: " + ", ".join(missing_columns)
            )
        for column in categories_map:
            prepared[column] = pd.Categorical(prepared[column])

    for column in categories_map:
        categories = prepared[column].cat.categories
        if not pd.api.types.is_bool_dtype(categories.dtype):
            prepared[column] = prepared[column].cat.rename_categories(str)
    return PTFrame(prepared), categories_map


def _resolve_density_dtype_overrides(
    dtype_overrides,
    X_processed: pd.DataFrame,
    t_processed: pd.DataFrame,
):
    """Resolve dtype overrides in the prepared density namespace."""
    if dtype_overrides is None:
        return None
    if isinstance(dtype_overrides, str) and dtype_overrides == _AUTO_DTYPE_OVERRIDE:
        dtype_overrides = {
            column: _AUTO_DTYPE_OVERRIDE for column in t_processed.columns
        }
    if not isinstance(dtype_overrides, Mapping):
        raise ValueError("dtype_overrides must be None, a mapping, or 'auto'")

    feature_columns = set(X_processed.columns)
    treatment_columns = set(t_processed.columns)
    resolved = {}
    for column, domain in dtype_overrides.items():
        column = str(column)
        in_features = column in feature_columns
        in_treatments = column in treatment_columns
        if in_features and in_treatments:
            raise ValueError(
                f"dtype_overrides['{column}'] refers to both a feature and treatment; "
                "rename one column"
            )
        if in_features:
            backend_column = column
            frame = X_processed
        elif in_treatments:
            backend_column = (
                column if column.startswith(TARGET_PREFIX) else TARGET_PREFIX + column
            )
            frame = t_processed
        else:
            raise ValueError(
                f"dtype_overrides['{column}'] refers to an unknown prepared column"
            )
        if domain == _AUTO_DTYPE_OVERRIDE:
            series = frame.to_arrow()[column].to_pandas() if isinstance(frame, PTFrame) else frame[column]
            domain = _auto_dtype_override(series, outcome=in_treatments)
            if domain is None:
                continue
        resolved[backend_column] = domain
    return resolved


def _prepare_density_training_data(X, t, dtype_overrides=None):
    """Prepare density inputs without coercing treatment columns to float."""
    X_df = X if isinstance(X, (pd.DataFrame, PTFrame)) else _preprocess_X(X)
    t_df = t if isinstance(t, PTFrame) else _coerce_density_treatment_dataframe(t)
    features, x_categories = _density_frame(X_df)
    treatments, t_categories = _density_frame(t_df)
    resolved = _resolve_density_dtype_overrides(dtype_overrides, features, treatments)
    return features, treatments, x_categories, t_categories, resolved


def _prepare_density_prediction_data(
    X, t, X_category_metadata, t_category_metadata
):
    """Prepare density prediction inputs with fit-time categorical levels."""
    features = _prepare_density_feature_prediction_data(X, X_category_metadata)
    t_df = t if isinstance(t, PTFrame) else _coerce_density_treatment_dataframe(t)
    treatments, _ = _density_frame(t_df, t_category_metadata)
    return features, treatments


def _prepare_density_feature_prediction_data(X, X_category_metadata):
    """Prepare density prediction features with fit-time categorical levels."""
    X_df = X if isinstance(X, (pd.DataFrame, PTFrame)) else _preprocess_X(X, X_category_metadata)
    features, _ = _density_frame(X_df, X_category_metadata)
    return features


def _validate_outcome_frames(estimator, y, *, y_val=None, role="target"):
    """Check native observation semantics before framework scalar conversion."""
    for frame, frame_role in ((y, role), (y_val, "validation target")):
        if isinstance(frame, PTFrame):
            estimator._native_estimator._validate_outcomes(frame, role=frame_role)
