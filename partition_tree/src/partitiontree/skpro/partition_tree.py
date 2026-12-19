import numpy as np
import pandas as pd
from pyo3_partition_tree import PTFrame, PyPartitionForest, PyPartitionTree
from partitiontree.skpro._frame import FrameRegressor

from partitiontree._sample_sizes import resolve_sample_size, resolve_split_limit
from partitiontree._partition_pickle import PartitionArtifactMixin
from partitiontree.utils import (
    _in_fitted_column_order,
    _prepare_marginal_features,
    _call_with_pyo3_panic_translation,
    _coerce_target_dataframe,
    _prepare_regression_training_data,
    _apply_frame_domains,
    _frame_domains,
    _prepare_regression_features,
    _preprocess_X,
    _preprocess_y,
)
from partitiontree.skpro._marginal import ReferenceMarginalMixin
from partitiontree.skpro.distribution import IntervalDistribution


class _OrdinaryRegressor(
    ReferenceMarginalMixin, PartitionArtifactMixin, FrameRegressor
):
    def _check_X(self, X, return_metadata=False):
        return super()._check_X(_in_fitted_column_order(X, self), return_metadata=return_metadata)

    def predict_marginal(self, X, *, over, reference=None, reference_sample_weights=None):
        """Return a target distribution conditioned on the observed features.

        Supply the observed feature columns in a DataFrame. At each split on
        a feature listed in ``over``, traversal follows both children. With a
        reference, mix the full forecasts of matching rows using positional
        reference weights (equal by default).
        """
        if reference is not None:
            return super().predict_marginal(
                X, over=over, reference=reference,
                reference_sample_weights=reference_sample_weights,
            )
        if reference_sample_weights is not None:
            raise ValueError("reference_sample_weights requires a reference")
        self.check_is_fitted()
        features, index, over = _prepare_marginal_features(
            X, over, getattr(self, "_categorical_metadata", None), _prepare_regression_features
        )
        backend = getattr(self, self._artifact_backend)
        batch = backend._predict_marginal_interval_batch(features, over=over)
        return IntervalDistribution.from_native(batch, index=index, columns=self._y_columns)


class PartitionTreeRegressor(_OrdinaryRegressor):
    """Estimate a scalar conditional distribution with a partition tree.

    Examples
    --------
    >>> import pandas as pd
    >>> from partitiontree.skpro import PartitionTreeRegressor
    >>> x = pd.DataFrame({"x": [0., 1., 2., 3.]})
    >>> y = pd.DataFrame({"y": [0., 0.5, 1., 1.5]})
    >>> law = PartitionTreeRegressor(max_leaves=1).fit(x, y).predict_proba(x)
    >>> law.mean().shape
    (4, 1)
    """

    _native_estimator = PyPartitionTree

    _artifact_adapter = "skpro.tree.regressor"
    _artifact_backend = "partition_tree_"

    _tags = {
        "authors": ["felipeangelimvieira"],
    }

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
        split_selection="max_gain",
    ):
        """Create a skpro regression partition-tree model.

        Parameters
        ----------
        row_subsampling_per_tree : float, str or None, default=None
            Fraction of training rows drawn at the root.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Whether row sampling draws with replacement.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            training row count.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        col_subsample_per_node : float or None, default=None
            Fraction of X columns sampled per node, rounded up.
        max_leaves : int or None, default=None
            Maximum terminal leaves per tree; ``None`` maps to ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.1
            Expansion factor for inferred continuous target bounds.
        min_samples_xy : float or str, default=0.0
            Minimum joint mass bound for candidate children.
        min_samples_x : float or str, default=1.0
            Minimum x-only mass bound.
        min_samples_y : float or str, default=1.0
            Minimum y-only mass bound.
        min_gain : float, default=0.0
            Minimum split gain.
        min_volume_fraction : float, default=0.1
            Minimum target-volume fraction that each child must carry.
        max_depth : int or None, default=None
            Tree depth cap; maps to a large value when ``None``.
        min_samples_split : float or str, default=2.0
            Minimum parent mass required to attempt a split.
        max_candidate_split_points : int or None, default=None
            Optional cap on candidate feature thresholds.
        split_selection : {"max_gain", "uniform"}, default="max_gain"
            Choose the largest gain or sample uniformly among admitted splits.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional Rust loss function name.
        random_state : int, default=42
            RNG seed.
        dtype_overrides : str or dict-like, default="auto"
            Per-column dtype override policy for preprocessing.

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
        self.split_selection = split_selection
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

    def _make_backend(self, n_rows, resolved_dtype_overrides=None):
        return _call_with_pyo3_panic_translation(
            PyPartitionTree,
            col_subsample_per_node=self.col_subsample_per_node,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_rows, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            max_leaves=self._max_leaves,
            split_selection=self.split_selection,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_rows, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_rows, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_rows, "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, n_rows, "min_samples_x"),
            min_samples_y=resolve_sample_size(self.min_samples_y, n_rows, "min_samples_y"),
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_rows, "min_samples_split"
            ),
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=resolved_dtype_overrides,
        )

    def _fit(self, X, y):
        """Fit the probabilistic partition tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix.
        y : array-like or DataFrame
            Continuous target(s).

        Returns
        -------
        self : PartitionTreeRegressor
            Fitted estimator.
        """
        (
            features,
            targets,
            self._y_columns,
            self._categorical_metadata,
        ) = _prepare_regression_training_data(X, y, self.dtype_overrides)
        self._target_domains = _frame_domains(targets)

        self.partition_tree_ = self._make_backend(features.height)

        try:
            _call_with_pyo3_panic_translation(
                self.partition_tree_.fit, features, targets, None
            )
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Error fitting {type(self).__name__}: {e}") from e
        return self

    def _predict(self, X):
        """Predict mean responses from the fitted tree as a DataFrame."""
        self.check_is_fitted()
        features = _prepare_regression_features(X, getattr(self, "_categorical_metadata", None))
        preds = _call_with_pyo3_panic_translation(
            self.partition_tree_.predict, features
        )
        result = preds.to_arrow().to_pandas()
        result.columns, result.index = self._y_columns, getattr(X, "index", pd.RangeIndex(len(X)))
        return result

    def _predict_proba(self, X):
        """Predict per-row piecewise-constant distributions.

        Returns
        -------
        IntervalDistribution
            Piecewise-constant predictive distribution for each row.
        """
        batch = self.partition_tree_.predict_interval_batch(self._features(X))
        return IntervalDistribution.from_native(
            batch, index=getattr(X, "index", pd.RangeIndex(len(X))), columns=self._y_columns
        )

    def _features(self, X):
        """Encode features the way ``fit`` did."""
        features, _, _ = _prepare_marginal_features(
            X, (), getattr(self, "_categorical_metadata", None), _prepare_regression_features
        )
        return features

    def apply_x(self, X):
        """Return every leaf each row's features can reach, for any target.

        A tree that splits on the target reaches one leaf per target-space
        region, so each row maps to a list of leaf indices rather than one.
        """
        features = self._features(X)
        return _call_with_pyo3_panic_translation(self.partition_tree_.apply_x, features)

    def apply_xy(self, X, y):
        """Return the leaf each ``(X, y)`` pair lands in.

        ``y`` may be given in any form ``fit`` accepts. The column names are
        forced to the ones ``fit`` recorded rather than re-derived from ``y``:
        skpro normalises ``y`` to a DataFrame before ``_fit`` sees it, so a bare
        Series or ndarray would otherwise coerce to the placeholder name
        ``target`` and fail to match the fitted target column.
        """
        features = self._features(X)
        y_df = _coerce_target_dataframe(y)
        if len(y_df.columns) != len(self._y_columns):
            raise ValueError(
                f"y has {len(y_df.columns)} column(s), expected "
                f"{len(self._y_columns)}: {list(self._y_columns)}"
            )
        y_df.columns = self._y_columns
        y_processed, _ = _preprocess_y(y_df)
        targets = _apply_frame_domains(PTFrame(y_processed.astype(float)), self._target_domains)
        return _call_with_pyo3_panic_translation(
            self.partition_tree_.apply_xy, features, targets
        )

    def get_leaves_info(self):
        """Return detailed information for each fitted leaf."""
        return _call_with_pyo3_panic_translation(self.partition_tree_.get_leaves_info)

    def get_feature_importances(self, normalize: bool = True) -> dict:
        """Return feature importances from cumulative split gain.

        Parameters
        ----------
        normalize : bool, default=True
            If True, normalize importances to sum to 1.

        Returns
        -------
        dict
            Feature names mapped to importance scores, sorted descending.
        """
        importances = _call_with_pyo3_panic_translation(
            self.partition_tree_.get_feature_importances, normalize
        )
        return dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {
            "max_leaves": 10,
            "max_depth": 3,
        }
        params2 = {
            "max_leaves": 20,
            "max_depth": 5,
            "min_samples_split": 5.0,
        }
        return [params1, params2]


class PartitionForestRegressor(_OrdinaryRegressor):
    """Estimate a scalar conditional distribution with a partition forest.

    Examples
    --------
    >>> import pandas as pd
    >>> from partitiontree.skpro import PartitionForestRegressor
    >>> x = pd.DataFrame({"x": [0., 1., 2., 3.]})
    >>> y = pd.DataFrame({"y": [0., 0.5, 1., 1.5]})
    >>> law = PartitionForestRegressor(max_leaves=1).fit(x, y).predict_proba(x)
    >>> law.mean().shape
    (4, 1)
    """

    _native_estimator = PyPartitionForest

    _artifact_adapter = "skpro.forest.regressor"
    _artifact_backend = "partition_forest_"

    _tags = {
        "authors": ["felipeangelimvieira"],
    }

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
        split_selection="max_gain",
    ):
        """Create a skpro probabilistic partition-tree forest.

        Parameters
        ----------
        n_estimators : int, default=100
            Number of trees in the ensemble.
        max_x_splits, max_y_splits : int, str, or None, default=None
            ``None`` leaves the corresponding axis uncapped. Named limits use the
            training row count.
            Maximum feature-side and target-side splits per tree. Zero disables that side.
        max_leaves : int or None, default=None
            Max leaves per tree; ``None`` maps to ``int(1e6)``.
        boundaries_expansion_factor : float, default=0.1
            Expansion factor for auto-derived continuous y-domain.
        min_samples_xy : float or str, default=0.0
            Minimum joint mass in each candidate child.
        min_samples_x : float or str, default=1.0
            Minimum x-only child mass.
        min_samples_y : float or str, default=1.0
            Minimum y-only child mass.
        min_gain : float, default=0.0
            Split gain threshold.
        min_volume_fraction : float, default=0.1
            Minimum target-volume share each child must retain.
        max_depth : int or None, default=None
            Tree depth cap for each member tree.
        min_samples_split : float or str, default=2.0
            Parent-mass threshold for attempting a split.
        row_subsampling_per_tree : float or str, default=1.0
            Fraction of rows sampled per tree.
        row_subsampling_per_tree_with_replacement : bool, default=True
            Bootstrap with replacement when ``True``.
        col_subsample_per_node : float, default=1.0
            Fraction of features sampled per split.
        max_candidate_split_points : int or None, default=None
            Candidate threshold cap per feature.
        split_selection : {"max_gain", "uniform"}, default="max_gain"
            Choose the largest gain or sample uniformly among admitted splits.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            How feature (X) splits search for their threshold. ``"exact"``
            scans every distinct value; ``"histogram"`` pre-bins each numeric
            feature and scans bin boundaries instead.
        x_max_bins : int, default=256
            Bin budget per numeric feature. Used only when
            ``x_split_backend="histogram"``.
        loss : str, optional
            Optional Rust loss function name.
        random_state : int, default=42
            RNG seed for tree-level stochasticity.
        dtype_overrides : str or dict-like, default="auto"
            Per-column preprocessing overrides.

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
        self.split_selection = split_selection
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

    def _make_backend(self, n_rows, resolved_dtype_overrides=None):
        return _call_with_pyo3_panic_translation(
            PyPartitionForest,
            n_estimators=self.n_estimators,
            max_leaves=self._max_leaves,
            split_selection=self.split_selection,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_rows, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_rows, "max_y_splits"),
            n_jobs=self.n_jobs,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_rows, "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, n_rows, "min_samples_x"),
            min_samples_y=resolve_sample_size(self.min_samples_y, n_rows, "min_samples_y"),
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            max_depth=self._max_depth,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_rows, "min_samples_split"
            ),
            col_subsample_per_node=self.col_subsample_per_node,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_rows, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            max_candidate_split_points=self.max_candidate_split_points,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            loss=self.loss,
            seed=self.random_state,
            dtype_overrides=resolved_dtype_overrides,
        )

    def _fit(self, X, y):
        """Fit each tree in the forest.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix.
        y : array-like or DataFrame
            Continuous target(s).
        """
        (
            features,
            targets,
            self._y_columns,
            self._categorical_metadata,
        ) = _prepare_regression_training_data(X, y, self.dtype_overrides)

        self.partition_forest_ = self._make_backend(features.height)

        _call_with_pyo3_panic_translation(
            self.partition_forest_.fit, features, targets, None
        )
        return self

    def _predict(self, X):
        """Predict ensemble-mean response as a DataFrame."""

        features = _prepare_regression_features(X, getattr(self, "_categorical_metadata", None))
        preds = _call_with_pyo3_panic_translation(
            self.partition_forest_.predict, features
        )
        result = preds.select(list(map(str, self._y_columns))).to_arrow().to_pandas()
        result.columns = self._y_columns
        result.index = getattr(X, "index", pd.RangeIndex(len(X)))
        return result

    def _predict_proba(self, X):
        """Return the forest mixture as disjoint physical intervals."""
        self.check_is_fitted()
        features = _prepare_regression_features(X, getattr(self, "_categorical_metadata", None))
        batch = self.partition_forest_.predict_interval_batch(features)
        return IntervalDistribution.from_native(
            batch, index=getattr(X, "index", pd.RangeIndex(len(X))), columns=self._y_columns
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {
            "n_estimators": 5,
            "max_leaves": 10,
            "max_depth": 3,
        }
        params2 = {
            "n_estimators": 3,
            "max_leaves": 20,
            "max_depth": 5,
            "min_samples_split": 5.0,
        }
        return [params1, params2]
