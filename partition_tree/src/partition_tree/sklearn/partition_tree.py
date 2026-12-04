import warnings
from collections import Counter, defaultdict
from itertools import repeat
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from pyo3_partition_tree import PyPartitionForest, PyPartitionTree
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from partition_tree._marginal import ReferenceClassifierMixin, ReferenceRegressorMixin
from partition_tree._sample_sizes import resolve_sample_size, resolve_split_limit
from partition_tree._partition_pickle import PartitionArtifactMixin
from partition_tree.utils import (
    _named_features,
    _in_fitted_column_order,
    _prepare_marginal_features,
    _call_with_pyo3_panic_translation,
    _coerce_target_dataframe,
    _convert_int_to_float64,
    _convert_string_columns_to_categorical,
    _prepare_regression_features,
    _prepare_regression_training_data,
    _preprocess,
    _preprocess_X,
    _resolve_dtype_overrides,
    _target_override_names,
)


def _prepare_classification_training_data(
    X, y
) -> Tuple[pl.DataFrame, pl.DataFrame, List[str], dict, List[str]]:
    y_df = _coerce_target_dataframe(y)
    X_processed, y_processed = _preprocess(
        X, y_df, categorical_targets=y_df.columns.to_list()
    )

    # Probability dictionaries are keyed by the prepared target names.
    y_columns = y_processed.columns.to_list()

    target_column = y_processed.columns[0]

    y_processed = y_processed.astype(str)
    y_processed = y_processed.copy()
    y_processed[target_column] = pd.Categorical(y_processed[target_column])

    enum_categories = list(y_processed[target_column].cat.categories)

    X_pol = pl.DataFrame(_convert_int_to_float64(X_processed))
    X_pol = _convert_int_to_float64(X_pol)
    X_pol, categorical_metadata = _convert_string_columns_to_categorical(
        X_pol, return_categories=True
    )

    # Build the y polars DataFrame as an Enum column.
    #
    # The Rust backend receives the target as an Enum column (via pyo3-polars).
    # Enum physical codes are deterministic: they equal the position of each
    # category in the ``enum_categories`` list (which is lexicographically
    # sorted).  The Rust tree builder sees these codes and creates domain
    # names ``cat_0``, ``cat_1``, … corresponding to positions 0, 1, … in
    # the Enum category list.
    #
    # Therefore the correct mapping is simply ``cat_N → enum_categories[N]``.
    # A previous attempt tried to reconstruct the mapping from a pl.Categorical
    # Series (using the Polars global string cache), but Categorical physical
    # codes depend on insertion order / cache state and do NOT match the Enum
    # ordering that Rust actually observes.
    cat_to_class = list(enum_categories)  # cat_N → enum_categories[N]

    y_pol_cat = pl.DataFrame(y_processed)
    y_pol = y_pol_cat.cast(pl.Enum(categories=enum_categories))

    return X_pol, y_pol, y_columns, categorical_metadata, cat_to_class


def _prepare_classification_targets(y, y_columns, enum_categories) -> pl.DataFrame:
    """Encode targets the way ``fit`` did, so ``apply_xy`` routes on the same codes.

    ``fit`` stringifies the labels and hands the backend an Enum column whose
    physical codes are positions in ``enum_categories``. Re-deriving the
    categories from ``y`` here would renumber them whenever a class is absent,
    so the fitted list is reused verbatim.
    """
    y_df = _coerce_target_dataframe(y)
    if len(y_df.columns) != len(y_columns):
        raise ValueError(
            f"y has {len(y_df.columns)} column(s), expected {len(y_columns)}"
        )
    y_df = y_df.astype(str)
    y_df.columns = y_columns
    return pl.DataFrame(y_df).cast(pl.Enum(categories=enum_categories))


def _prepare_classification_features(
    X, categorical_metadata: Optional[dict] = None
) -> pl.DataFrame:
    X_processed = _preprocess_X(X, categorical_metadata)
    X_pol = pl.DataFrame(_convert_int_to_float64(X_processed))
    X_pol = _convert_string_columns_to_categorical(
        X_pol, categories_map=categorical_metadata
    )
    return _convert_int_to_float64(X_pol)


def _probabilities_from_piecewise(
    piecewise_proba,
    classes: List[str],
    target_column: str,
    enum_categories: Optional[List[str]] = None,
    *,
    smoothing: Optional[float] = 1e-8,
) -> np.ndarray:
    n_samples = len(piecewise_proba)
    n_classes = len(classes)
    probabilities = np.empty((n_samples, n_classes))

    # Build a mapping from cat_N domain names to original class strings
    # The Rust backend returns domain names like ['cat_0', 'cat_1', ...]
    # which correspond positionally to enum_categories ['0', '1', ...]
    cat_to_class: Optional[dict] = None
    if enum_categories is not None:
        cat_to_class = {f"cat_{i}": cat for i, cat in enumerate(enum_categories)}

    for i, dist in enumerate(piecewise_proba):
        cat_probs = _call_with_pyo3_panic_translation(dist.category_probabilities)
        domain_names = _call_with_pyo3_panic_translation(
            dist.categorical_domain_names, target_column
        )

        if target_column in cat_probs and domain_names is not None:
            probs = cat_probs[target_column]
            # Remap cat_N domain names to actual category strings
            if cat_to_class is not None:
                resolved_names = [cat_to_class.get(n, n) for n in domain_names]
            else:
                resolved_names = domain_names
            name_to_prob = dict(zip(resolved_names, probs))
            probabilities[i, :] = [name_to_prob.get(str(c), 0.0) for c in classes]
        else:
            probabilities[i, :] = 0.0

    if smoothing is None:
        return probabilities
    probabilities = probabilities + smoothing
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _leaf_key(leaves):
    """Identify a row's x-partition by the full set of leaves it can reach.

    ``apply_x`` returns every leaf reachable by a row's features — one per
    target-space region when the tree splits on the target. The set as a whole
    is what identifies the x-partition, so it is the key; any single member
    would do equally well, but only because it determines the same partition.
    """
    return tuple(sorted(leaves))


def _build_leaf_class_probs(backend, X_pol, y, sample_weights):
    """Build per-leaf class frequency distributions from training data.

    The partition tree groups categorical target values into partitions and
    assigns uniform density within each group.  This function computes the
    actual class frequencies within each x-partition leaf so that
    ``_refine_probabilities_with_leaf_frequencies`` can break those ties.
    """
    leaf_ids = _call_with_pyo3_panic_translation(backend.apply_x, X_pol)
    y_flat = np.asarray(y).ravel()

    leaf_class_counts = defaultdict(Counter)
    weights = repeat(1) if sample_weights is None else np.asarray(sample_weights).ravel()
    for leaves, label, weight in zip(leaf_ids, y_flat, weights):
        leaf_class_counts[_leaf_key(leaves)][label] += weight

    leaf_class_probs = {}
    for leaf_id, counts in leaf_class_counts.items():
        total_in_leaf = sum(counts.values())
        if total_in_leaf > 0:
            leaf_class_probs[leaf_id] = {c: n / total_in_leaf for c, n in counts.items()}
    return leaf_class_probs


def _refine_probabilities_with_leaf_frequencies(
    probabilities, leaf_ids, leaf_class_probs, classes
):
    """Refine density-based probabilities using per-leaf class frequencies.

    The density estimator assigns uniform probability to all categories
    within the same target-space partition group.  This function preserves
    the inter-group probability ratios but redistributes probability
    *within* each tied group according to the empirical class frequencies
    observed in the corresponding x-partition leaf.
    """
    if leaf_class_probs is None or leaf_ids is None:
        return probabilities

    refined = probabilities.copy()

    for i, leaves in enumerate(leaf_ids):
        freqs = leaf_class_probs.get(_leaf_key(leaves))
        if freqs is None:
            continue

        row = refined[i]
        # Identify groups of classes sharing the same probability (tied)
        unique_probs = np.unique(np.round(row, 12))
        for p in unique_probs:
            tied_mask = np.isclose(row, p, rtol=1e-10)
            n_tied = tied_mask.sum()
            if n_tied <= 1:
                continue

            # Redistribute this group's total probability by class frequency
            tied_indices = np.where(tied_mask)[0]
            group_total = p * n_tied
            freq_weights = np.array([freqs.get(classes[j], 1e-8) for j in tied_indices])
            freq_sum = freq_weights.sum()
            if freq_sum > 0:
                for k, j in enumerate(tied_indices):
                    refined[i, j] = group_total * freq_weights[k] / freq_sum

    return refined


def _resolve_sample_weights(sample_weight, sample_weights):
    if sample_weight is not None and sample_weights is not None:
        raise ValueError("Pass either sample_weight or sample_weights, not both")
    weights = sample_weight if sample_weight is not None else sample_weights
    if isinstance(weights, (pd.DataFrame, pl.DataFrame)):
        if weights.shape[1] != 1:
            raise ValueError("sample_weight must have one column")
        return np.asarray(weights).ravel()
    return None if weights is None else np.asarray(weights)


def _wrap_sample_weights(sample_weights):
    if sample_weights is None:
        return None
    if isinstance(sample_weights, pl.DataFrame):
        return sample_weights
    return pl.DataFrame({"sample_weights": sample_weights})


def _warn_if_minority_class_below_min_samples_y(y_pol, sample_weights, min_samples_y):
    class_codes = y_pol.to_series().to_physical().to_numpy()
    class_support = np.bincount(class_codes, weights=sample_weights)
    if class_support.size <= 1:
        return
    min_samples_y = float(min_samples_y)
    minority_support = class_support.min()
    if min_samples_y > minority_support:
        warnings.warn(
            f"min_samples_y={min_samples_y} exceeds the minority class support of "
            f"{minority_support}. This can prevent categorical target splits.",
            UserWarning,
            stacklevel=3,
        )


class _OrdinaryClassifier(ReferenceClassifierMixin, PartitionArtifactMixin, ClassifierMixin, BaseEstimator):
    def predict_proba(self, X):
        """Predict one probability per sample and class in ``classes_`` order."""
        check_is_fitted(self)
        features, _, _ = _prepare_marginal_features(
            X, (), getattr(self, "_categorical_metadata", None), _prepare_classification_features
        )
        return self._predict_proba_polars(features, over=())

    def _predict_proba_polars(self, features, *, over):
        backend = getattr(self, self._artifact_backend)
        if over:
            laws = _call_with_pyo3_panic_translation(backend._predict_proba_marginal, features, over=over)
        else:
            laws = _call_with_pyo3_panic_translation(backend.predict_proba, features)
        probabilities = _probabilities_from_piecewise(
            laws, self.classes_, self._y_columns[0], enum_categories=self._enum_categories
        )
        if self._leaf_class_probs is None:
            return probabilities
        leaves = _call_with_pyo3_panic_translation(backend.apply_x, features)
        return _refine_probabilities_with_leaf_frequencies(
            probabilities, leaves, self._leaf_class_probs, self.classes_
        )

    def predict_marginal(self, X, *, over, reference=None, reference_sample_weights=None):
        """Return one row of class probabilities per query, with columns in classes_ order.

        Supply the observed features in a named DataFrame and list the rest in
        ``over``. Supply a full reference to average matching rows' class
        probabilities with optional positional weights. Without a reference,
        traversal follows both children at splits on omitted features.
        """
        if reference is not None:
            return super().predict_marginal(X, over=over, reference=reference,
                                            reference_sample_weights=reference_sample_weights)
        if reference_sample_weights is not None:
            raise ValueError("reference_sample_weights requires a reference DataFrame")
        check_is_fitted(self)
        features, index, over = _prepare_marginal_features(
            X, over, getattr(self, "_categorical_metadata", None), _prepare_classification_features
        )
        probabilities = self._predict_proba_polars(features, over=over)
        return pd.DataFrame(probabilities, index=index, columns=self.classes_)


class _OrdinaryRegressor(ReferenceRegressorMixin, PartitionArtifactMixin, RegressorMixin, BaseEstimator):
    def _reference_law(self, full):
        features = _prepare_regression_features(full, getattr(self, "_categorical_metadata", None))
        return getattr(self, self._artifact_backend).predict_distribution(features)

    def predict_marginal(self, X, *, over, reference=None, reference_sample_weights=None):
        """Return a row-aligned native batch of conditional target distributions.

        List the omitted fitted feature names in ``over`` and supply the
        remaining columns in a DataFrame. Supply a full reference to average
        matching rows' laws with optional positional weights. Without a
        reference, both children are reachable at each omitted split.
        """
        if reference is not None:
            return super().predict_marginal(X, over=over, reference=reference,
                                            reference_sample_weights=reference_sample_weights)
        if reference_sample_weights is not None:
            raise ValueError("reference_sample_weights requires a reference DataFrame")
        check_is_fitted(self)
        features, _, over = _prepare_marginal_features(
            X, over, getattr(self, "_categorical_metadata", None), _prepare_regression_features
        )
        return getattr(self, self._artifact_backend).predict_marginal(features, over=over)


class PartitionTreeClassifier(_OrdinaryClassifier):

    _artifact_adapter = "sklearn.tree.classifier"
    _artifact_backend = "partition_tree_"
    _task = "classification"

    def __init__(
        self,
        max_leaves=None,
        boundaries_expansion_factor=0.0,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.0,
        max_depth=None,
        min_samples_split=2.0,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        random_state=42,
        dtype_overrides=None,
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        col_subsample_per_node=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
    ):
        """Create a single partition tree classifier.

        Parameters
        ----------
        row_subsampling_per_tree : float, str or None, default=None
            Fraction of training rows drawn at the root.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Whether row sampling draws with replacement.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            total training weight when weighted, or the training row count otherwise.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        col_subsample_per_node : float or None, default=None
            Fraction of X columns sampled per node, rounded up.
        max_leaves : int or None, default=None
            Maximum number of terminal leaves. ``None`` disables the bound in
            Python and maps to an internal cap of ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.0
            Expansion factor for automatic continuous target bounds. For this
            classifier target is categorical, so this value is forwarded but
            generally has no effect.
        min_samples_xy : float or str, default=0.0
            Minimum joint (X, Y) mass in each child.
        min_samples_x : float or str, default=1.0
            Minimum x-only mass for each child node.
        min_samples_y : float or str, default=1.0
            Minimum y-only mass for each child node.
        min_gain : float, default=0.0
            Minimum split gain required to accept a split.
        min_volume_fraction : float, default=0.0
            Lower bound on target-space volume fraction for each child in
            continuous splits. For categorical targets this is usually inactive.
        max_depth : int or None, default=None
            Maximum depth of tree levels. ``None`` maps to a large internal
            depth cap, matching the rust default behavior.
        min_samples_split : float or str, default=2.0
            Minimum parent mass required before attempting a split.
        max_candidate_split_points : int or None, default=None
            If set, cap the number of candidate feature thresholds evaluated
            per split.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional loss function name forwarded to Rust:
            ``"conditional_log_loss"``, ``"balanced_log_loss"``, or
            ``"mise"``.
        random_state : int, optional
            RNG seed for stochastic procedures in Rust.
        dtype_overrides : dict-like, default=None
            Optional explicit per-column dtype overrides passed to the Rust
            wrapper.

        Notes
        -----
        Python resolves ``"sqrt"``, ``"log"`` (natural log), ``"log2"`` and
        ``"log10"`` against the fitting row count before sampling.
        A rule on a minimum gives a count. A rule on
        ``row_subsampling_per_tree`` gives a count divided by the fitting row
        count. The tree rounds the draw count down, with at least one draw.
        """
        self.max_leaves = max_leaves
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_candidate_split_points = max_candidate_split_points
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.loss = loss
        self.col_subsample_per_node = col_subsample_per_node
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.random_state = random_state
        self.dtype_overrides = dtype_overrides
        super().__init__()

    @property
    def _max_leaves(self):
        return self.max_leaves if self.max_leaves is not None else np.iinfo(np.uintp).max

    @property
    def _max_depth(self):
        return self.max_depth if self.max_depth is not None else int(1e6)

    def fit(self, X, y, sample_weight=None, *, sample_weights=None):
        """Fit the tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix.
        y : array-like or Series
            Discrete class labels, including integer-valued floats.
        sample_weight : array-like, DataFrame, or None, default=None
            Optional per-row sample weights.
        sample_weights : array-like, DataFrame, or None, default=None
            Alternate keyword for sample_weight; supply only one argument.

        Returns
        -------
        self : PartitionTreeClassifier
            Fitted estimator.
        """
        sample_weights = _resolve_sample_weights(sample_weight, sample_weights)
        X = _named_features(X)
        if y is None:
            raise ValueError("This estimator requires y to be passed, but the target y is None")
        if not isinstance(y, (pd.DataFrame, pd.Series)):
            y = np.asarray(y)
        n_samples = len(y)
        n_weighted_samples = n_samples if sample_weights is None else sample_weights.sum(dtype=float)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder()
        self.label_encoder_.fit(y)

        (
            X_pol,
            y_pol,
            self._y_columns,
            self._categorical_metadata,
            self._enum_categories,
        ) = _prepare_classification_training_data(X, y)
        dtype_overrides = _resolve_dtype_overrides(
            self.dtype_overrides, X_pol, y_pol,
            _target_override_names(y, self._y_columns), categorical_target=True,
        )
        min_samples_y = resolve_sample_size(self.min_samples_y, n_samples, "min_samples_y")
        backend = _call_with_pyo3_panic_translation(
            PyPartitionTree,
            col_subsample_per_node=self.col_subsample_per_node,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_samples, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            max_leaves=self._max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_weighted_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_weighted_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_samples, "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, n_samples, "min_samples_x"),
            min_samples_y=min_samples_y,
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_samples, "min_samples_split"
            ),
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=dtype_overrides,
        )

        self.classes_ = self.label_encoder_.classes_

        _call_with_pyo3_panic_translation(
            backend.fit, X_pol, y_pol, _wrap_sample_weights(sample_weights)
        )
        _warn_if_minority_class_below_min_samples_y(y_pol, sample_weights, min_samples_y)
        self.partition_tree_ = backend

        # Build per-leaf class frequency table for refining within-group probs
        self._leaf_class_probs = _build_leaf_class_probs(
            self.partition_tree_, X_pol, y, sample_weights
        )

        return self

    def predict(self, X):
        """Predict class labels for each sample in ``X``."""
        check_is_fitted(self)
        probas = self.predict_proba(X)
        best_class_idx = np.argmax(probas, axis=1)
        return self.classes_[best_class_idx]

    def apply_x(self, X):
        """Return every leaf each sample's features can reach, for any target.

        A tree that splits on the target reaches one leaf per target-space
        region, so each row maps to a list of leaf indices rather than one.
        """
        check_is_fitted(self)
        X_pol, _, _ = _prepare_marginal_features(
            X, (), getattr(self, "_categorical_metadata", None), _prepare_classification_features
        )
        return _call_with_pyo3_panic_translation(self.partition_tree_.apply_x, X_pol)

    def apply_xy(self, X, y):
        """Return the leaf each ``(X, y)`` pair lands in."""
        check_is_fitted(self)
        X_pol, _, _ = _prepare_marginal_features(
            X, (), getattr(self, "_categorical_metadata", None), _prepare_classification_features
        )
        y_pol = _prepare_classification_targets(
            y, self._y_columns, self._enum_categories
        )
        return _call_with_pyo3_panic_translation(
            self.partition_tree_.apply_xy, X_pol, y_pol
        )

    def get_leaves_info(self):
        """Return detailed per-leaf metadata from the fitted tree."""
        check_is_fitted(self)
        return _call_with_pyo3_panic_translation(
            self.partition_tree_.get_leaves_info
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class PartitionForestClassifier(_OrdinaryClassifier):

    _artifact_adapter = "sklearn.forest.classifier"
    _artifact_backend = "partition_forest_"
    _task = "classification"

    def __init__(
        self,
        n_estimators=100,
        max_leaves=None,
        boundaries_expansion_factor=0.0,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0,
        max_depth=None,
        min_samples_split=2.0,
        row_subsampling_per_tree=0.8,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=0.8,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        random_state=None,
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        dtype_overrides=None,
    ):
        """Create a partition-tree classifier forest.

        Parameters
        ----------
        n_estimators : int, default=100
            Number of trees in the ensemble.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            total training weight when weighted, or the training row count otherwise.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        max_leaves : int or None, default=None
            Maximum leaves per tree. ``None`` maps to an internal cap of
            ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.0
            Expansion factor for continuous target boundaries.
        min_samples_xy : float or str, default=0.0
            Minimum joint mass in each child for accepted splits.
        min_samples_x : float or str, default=1.0
            Minimum x-only mass in each child.
        min_samples_y : float or str, default=1.0
            Minimum y-only mass in each child.
        min_gain : float, default=0.0
            Minimum split gain.
        min_volume_fraction : float, default=0
            Minimum target-volume fraction lower bound on children.
        max_depth : int or None, default=None
            Maximum tree depth for each tree.
        min_samples_split : float or str, default=2.0
            Minimum parent mass required to attempt a split.
        row_subsampling_per_tree : float or str, default=0.8
            Fraction of rows drawn for each tree.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Whether bootstrap sampling for trees is with replacement.
        col_subsample_per_node : float, default=0.8
            Fraction of feature columns sampled per split search.
        max_candidate_split_points : int or None, default=None
            Optional limit on candidate feature thresholds per split.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional loss function passed through to Rust.
        dtype_overrides : dict or None, default=None
            Native dtype overrides by column name.
        random_state : int, optional
            Base seed for forest-level stochasticity.

        Notes
        -----
        Python resolves ``"sqrt"``, ``"log"`` (natural log), ``"log2"`` and
        ``"log10"`` against the fitting row count before sampling.
        A rule on a minimum gives a count. A rule on
        ``row_subsampling_per_tree`` gives a count divided by the fitting row
        count. The tree rounds the draw count down, with at least one draw.
        """
        self.n_estimators = n_estimators
        self.max_leaves = max_leaves
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.loss = loss
        self.dtype_overrides = dtype_overrides
        self.random_state = random_state
        super().__init__()

    @property
    def _max_leaves(self):
        return self.max_leaves if self.max_leaves is not None else np.iinfo(np.uintp).max

    @property
    def _max_depth(self):
        return self.max_depth if self.max_depth is not None else int(1e6)

    def fit(self, X, y, sample_weight=None, *, sample_weights=None):
        """Fit all trees in the forest.

        Parameters
        ----------
        X : array-like
            Feature matrix.
        y : array-like
            Discrete class labels, including integer-valued floats.
        sample_weight : array-like or DataFrame, default=None
            Optional sample weights.
        sample_weights : array-like or DataFrame, default=None
            Alternate keyword for sample_weight; supply only one argument.

        Returns
        -------
        self : PartitionForestClassifier
            Fitted estimator.
        """
        sample_weights = _resolve_sample_weights(sample_weight, sample_weights)
        X = _named_features(X)
        if y is None:
            raise ValueError("This estimator requires y to be passed, but the target y is None")
        if not isinstance(y, (pd.DataFrame, pd.Series)):
            y = np.asarray(y)
        n_samples = len(y)
        n_weighted_samples = n_samples if sample_weights is None else sample_weights.sum(dtype=float)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder()
        self.label_encoder_.fit(y)

        (
            X_pol,
            y_pol,
            self._y_columns,
            self._categorical_metadata,
            self._enum_categories,
        ) = _prepare_classification_training_data(X, y)
        dtype_overrides = _resolve_dtype_overrides(
            self.dtype_overrides, X_pol, y_pol,
            _target_override_names(y, self._y_columns), categorical_target=True,
        )
        min_samples_y = resolve_sample_size(self.min_samples_y, n_samples, "min_samples_y")
        backend = _call_with_pyo3_panic_translation(
            PyPartitionForest,
            n_estimators=self.n_estimators,
            max_leaves=self._max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_weighted_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_weighted_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_samples, "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, n_samples, "min_samples_x"),
            min_samples_y=min_samples_y,
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_samples, "min_samples_split"
            ),
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_samples, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node=self.col_subsample_per_node,
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=dtype_overrides,
        )

        self.classes_ = self.label_encoder_.classes_

        _call_with_pyo3_panic_translation(
            backend.fit, X_pol, y_pol, _wrap_sample_weights(sample_weights)
        )
        _warn_if_minority_class_below_min_samples_y(y_pol, sample_weights, min_samples_y)
        self.partition_forest_ = backend

        # Leaf-frequency refinement is tree-only — see predict_proba below.
        self._leaf_class_probs = None

        return self

    def predict(self, X):
        """Predict class labels for each sample in ``X``."""
        check_is_fitted(self)
        probas = self.predict_proba(X)
        best_class_idx = np.argmax(probas, axis=1)
        return self.classes_[best_class_idx]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class PartitionTreeRegressor(_OrdinaryRegressor):

    _artifact_adapter = "sklearn.tree.regressor"
    _artifact_backend = "partition_tree_"
    _task = "regression"

    def __init__(
        self,
        max_leaves=None,
        boundaries_expansion_factor=0.1,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.1,
        max_depth=None,
        min_samples_split=2.0,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        random_state=42,
        dtype_overrides="auto",
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        col_subsample_per_node=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
    ):
        """Create a single partition-tree probabilistic regressor.

        Parameters
        ----------
        row_subsampling_per_tree : float, str or None, default=None
            Fraction of training rows drawn at the root.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Whether row sampling draws with replacement.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            total training weight when weighted, or the training row count otherwise.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        col_subsample_per_node : float or None, default=None
            Fraction of X columns sampled per node, rounded up.
        max_leaves : int or None, default=None
            Maximum number of terminal leaves; ``None`` maps to ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.1
            Expansion for automatic y-domain boundaries when target is
            continuous.
        min_samples_xy : float or str, default=0.0
            Minimum joint mass in each child.
        min_samples_x : float or str, default=1.0
            Minimum x-only mass in each child.
        min_samples_y : float or str, default=1.0
            Minimum y-only mass in each child.
        min_gain : float, default=0.0
            Minimum gain threshold for accepting a split.
        min_volume_fraction : float, default=0.1
            Minimum target-volume fraction lower bound for each child.
        max_depth : int or None, default=None
            Tree depth cap, mapped to a large internal value when ``None``.
        min_samples_split : float or str, default=2.0
            Minimum parent mass required to attempt a split.
        max_candidate_split_points : int or None, default=None
            Optional cap on candidate thresholds per feature.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional loss function passed to Rust.
        random_state : int, optional
            RNG seed.
        dtype_overrides : str or dict-like, default="auto"
            Passed to preprocessing helpers and Rust tree builder.

        Notes
        -----
        Python resolves ``"sqrt"``, ``"log"`` (natural log), ``"log2"`` and
        ``"log10"`` against the fitting row count before sampling.
        A rule on a minimum gives a count. A rule on
        ``row_subsampling_per_tree`` gives a count divided by the fitting row
        count. The tree rounds the draw count down, with at least one draw.
        The sklearn and skpro tree regressors expose the same options.
        Both default to 0.1 boundary expansion and 0.0 joint child support.
        """
        self.max_leaves = max_leaves
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_candidate_split_points = max_candidate_split_points
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.loss = loss
        self.col_subsample_per_node = col_subsample_per_node
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.random_state = random_state
        self.dtype_overrides = dtype_overrides
        super().__init__()

    @property
    def _max_leaves(self):
        return self.max_leaves if self.max_leaves is not None else np.iinfo(np.uintp).max

    @property
    def _max_depth(self):
        return self.max_depth if self.max_depth is not None else int(1e6)

    def fit(self, X, y, sample_weight=None, *, sample_weights=None):
        """Fit the regressor.

        Parameters
        ----------
        X : array-like or DataFrame
            Features.
        y : array-like or DataFrame
            Continuous target(s). Multi-output is supported.
        sample_weight : array-like or DataFrame, default=None
            Optional per-row weights.
        sample_weights : array-like or DataFrame, default=None
            Alternate keyword for sample_weight; supply only one argument.

        Returns
        -------
        self : PartitionTreeRegressor
            Fitted estimator.
        """
        sample_weights = _resolve_sample_weights(sample_weight, sample_weights)
        X, y = validate_data(
            self, _named_features(X), y, accept_sparse=False, multi_output=True, skip_check_array=True
        )
        if not isinstance(y, (pd.DataFrame, pd.Series)):
            y = np.asarray(y)
        n_weighted_samples = len(y) if sample_weights is None else sample_weights.sum(dtype=float)

        (
            X_pol,
            y_pol,
            self._y_columns,
            self._categorical_metadata,
            resolved_dtype_overrides,
        ) = _prepare_regression_training_data(X, y, self.dtype_overrides)

        backend = _call_with_pyo3_panic_translation(
            PyPartitionTree,
            col_subsample_per_node=self.col_subsample_per_node,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, len(y), "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            max_leaves=self._max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_weighted_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_weighted_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, len(y), "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, len(y), "min_samples_x"),
            min_samples_y=resolve_sample_size(self.min_samples_y, len(y), "min_samples_y"),
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, len(y), "min_samples_split"
            ),
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=resolved_dtype_overrides,
        )

        _call_with_pyo3_panic_translation(
            backend.fit, X_pol, y_pol, _wrap_sample_weights(sample_weights)
        )
        self.partition_tree_ = backend
        return self

    def predict(self, X):
        """Predict mean responses for each row in ``X``."""
        check_is_fitted(self)
        X = validate_data(
            self, _in_fitted_column_order(X, self), accept_sparse=False, reset=False, skip_check_array=True
        )
        X_pol = _prepare_regression_features(
            X, categorical_metadata=getattr(self, "_categorical_metadata", None)
        )

        predictions = _call_with_pyo3_panic_translation(
            self.partition_tree_.predict, X_pol
        )
        predictions_df = predictions.select(list(map(str, self._y_columns))).to_pandas()
        if len(self._y_columns) == 1:
            return predictions_df.iloc[:, 0].values
        return predictions_df.values

    def _predict_piecewise_proba(self, X):
        """Predict per-row piecewise-constant target distributions.

        Returns
        -------
        list
            Per-row ``PyPiecewiseDistribution`` objects for the model's
            predictive density.
        """
        check_is_fitted(self)
        X = validate_data(
            self, _in_fitted_column_order(X, self), accept_sparse=False, reset=False, skip_check_array=True
        )
        X_pol = _prepare_regression_features(
            X, categorical_metadata=getattr(self, "_categorical_metadata", None)
        )
        return _call_with_pyo3_panic_translation(
            self.partition_tree_.predict_proba, X_pol
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class PartitionForestRegressor(_OrdinaryRegressor):

    _artifact_adapter = "sklearn.forest.regressor"
    _artifact_backend = "partition_tree_"
    _task = "regression"

    def __init__(
        self,
        n_estimators=100,
        max_leaves=None,
        boundaries_expansion_factor=0.1,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.1,
        max_depth=None,
        min_samples_split=2.0,
        row_subsampling_per_tree=1.0,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=1.0,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        random_state=42,
        dtype_overrides="auto",
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
    ):
        """Create a partition-tree probabilistic regressor forest.

        Parameters
        ----------
        n_estimators : int, default=100
            Number of trees in the ensemble.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            total training weight when weighted, or the training row count otherwise.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        max_leaves : int or None, default=None
            Maximum number of terminal leaves per tree. ``None`` maps to
            ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.1
            Expansion factor for automatic continuous target bounds.
        min_samples_xy : float or str, default=0.0
            Minimum joint child mass.
        min_samples_x : float or str, default=1.0
            Minimum x-only child mass.
        min_samples_y : float or str, default=1.0
            Minimum y-only child mass.
        min_gain : float, default=0.0
            Minimum split gain.
        min_volume_fraction : float, default=0.1
            Target-volume fraction threshold for children.
        max_depth : int or None, default=None
            Depth cap per tree; maps to a large value if ``None``.
        min_samples_split : float or str, default=2.0
            Minimum parent mass required to attempt a split.
        row_subsampling_per_tree : float or str, default=1.0
            Fraction of rows sampled per tree.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Whether per-tree row sampling is with replacement.
        col_subsample_per_node : float, default=1.0
            Fraction of candidate features tested at each split.
        max_candidate_split_points : int or None, default=None
            Optional cap on candidate thresholds per feature.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional Rust loss function for splits.
        random_state : int, optional
            RNG seed used for tree subsampling.
        dtype_overrides : str or dict-like, default="auto"
            Preprocessing overrides for schema handling.

        Notes
        -----
        Python resolves ``"sqrt"``, ``"log"`` (natural log), ``"log2"`` and
        ``"log10"`` against the fitting row count before sampling.
        A rule on a minimum gives a count. A rule on
        ``row_subsampling_per_tree`` gives a count divided by the fitting row
        count. The tree rounds the draw count down, with at least one draw.
        The sklearn and skpro forest regressors expose the same options.
        Both default to full-size row bootstrap samples, all columns per node,
        0.0 joint child support, and 0.1 boundary expansion.
        """
        self.n_estimators = n_estimators
        self.max_leaves = max_leaves
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.loss = loss
        self.random_state = random_state
        self.dtype_overrides = dtype_overrides
        super().__init__()

    @property
    def _max_leaves(self):
        return self.max_leaves if self.max_leaves is not None else np.iinfo(np.uintp).max

    @property
    def _max_depth(self):
        return self.max_depth if self.max_depth is not None else int(1e6)

    def fit(self, X, y, sample_weight=None, *, sample_weights=None):
        """Fit the regressor forest.

        Parameters
        ----------
        X : array-like
            Feature matrix.
        y : array-like or DataFrame
            Continuous target(s).
        sample_weight : array-like or DataFrame, optional
            Optional per-row weights.
        sample_weights : array-like or DataFrame, optional
            Alternate keyword for sample_weight; supply only one argument.

        Returns
        -------
        self : PartitionForestRegressor
            Fitted estimator.
        """
        sample_weights = _resolve_sample_weights(sample_weight, sample_weights)
        X, y = validate_data(
            self, _named_features(X), y, accept_sparse=False, multi_output=True, skip_check_array=True
        )
        if not isinstance(y, (pd.DataFrame, pd.Series)):
            y = np.asarray(y)
        n_weighted_samples = len(y) if sample_weights is None else sample_weights.sum(dtype=float)

        (
            X_pol,
            y_pol,
            self._y_columns,
            self._categorical_metadata,
            resolved_dtype_overrides,
        ) = _prepare_regression_training_data(X, y, self.dtype_overrides)

        backend = _call_with_pyo3_panic_translation(
            PyPartitionForest,
            n_estimators=self.n_estimators,
            max_leaves=self._max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_weighted_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_weighted_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, len(y), "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, len(y), "min_samples_x"),
            min_samples_y=resolve_sample_size(self.min_samples_y, len(y), "min_samples_y"),
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, len(y), "min_samples_split"
            ),
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, len(y), "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node=self.col_subsample_per_node,
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=resolved_dtype_overrides,
        )

        _call_with_pyo3_panic_translation(
            backend.fit, X_pol, y_pol, _wrap_sample_weights(sample_weights)
        )
        self.partition_tree_ = backend
        return self

    def predict(self, X):
        """Predict mean responses for each row in ``X``."""
        check_is_fitted(self)
        X = validate_data(
            self, _in_fitted_column_order(X, self), accept_sparse=False, reset=False, skip_check_array=True
        )
        X_pol = _prepare_regression_features(
            X, categorical_metadata=getattr(self, "_categorical_metadata", None)
        )

        predictions = _call_with_pyo3_panic_translation(
            self.partition_tree_.predict, X_pol
        )
        predictions_df = predictions.select(list(map(str, self._y_columns))).to_pandas()
        if len(self._y_columns) == 1:
            return predictions_df.iloc[:, 0].values
        return predictions_df.values

    def _predict_piecewise_proba(self, X):
        """Predict per-row piecewise-constant distributions.

        Returns
        -------
        list
            A per-row list of ``PyPiecewiseDistribution`` objects.
        """
        check_is_fitted(self)
        X = validate_data(
            self, _in_fitted_column_order(X, self), accept_sparse=False, reset=False, skip_check_array=True
        )
        X_pol = _prepare_regression_features(
            X, categorical_metadata=getattr(self, "_categorical_metadata", None)
        )
        return _call_with_pyo3_panic_translation(
            self.partition_tree_.predict_proba, X_pol
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
