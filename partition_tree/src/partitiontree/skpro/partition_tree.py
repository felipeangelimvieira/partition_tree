import numpy as np
import pandas as pd
from pyo3_partition_tree import PTFrame
from partitiontree import core
from partitiontree.skpro._frame import FrameRegressor

from partitiontree._adapter import (
    fit_transaction, make_core, marginal_features, mean_frame, prepare_query,
    public_leaf_info, query_frame, training_frames,
)
from partitiontree.core import _operations as operations
from partitiontree.core._operations import _call_with_pyo3_panic_translation
from partitiontree.utils import (
    _in_fitted_column_order,
    _prepare_marginal_features,
    _coerce_target_dataframe,
    _prepare_regression_training_data,
    _prepare_regression_features,
)
from partitiontree.skpro._marginal import ReferenceMarginalMixin
from partitiontree.skpro.distribution import IntervalDistribution


class _OrdinaryRegressor(ReferenceMarginalMixin, FrameRegressor):
    def fit(self, X, y, C=None):
        with fit_transaction(self):
            if self.is_fitted:
                self.reset()
            return super().fit(X, y, C=C)

    def _fit(self, X, y):
        features, targets, columns, metadata = _prepare_regression_training_data(X, y, self.dtype_overrides)
        features, targets = training_frames(self, features, targets, columns)
        fitted = make_core(self, len(features))
        try:
            _call_with_pyo3_panic_translation(fitted.fit, features, targets)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Error fitting {type(self).__name__}: {exc}") from exc
        self.core_ = fitted
        self._y_columns = columns
        self._categorical_metadata = metadata
        return self

    def _features(self, X):
        self.check_is_fitted()
        features, _, _ = _prepare_marginal_features(
            X, (), getattr(self, "_categorical_metadata", None), _prepare_regression_features
        )
        return query_frame(self, features)

    def _predict(self, X):
        result = mean_frame(self.core_, self._features(X)).to_arrow().to_pandas()
        result.columns = self._y_columns
        result.index = getattr(X, "index", pd.RangeIndex(len(X)))
        return result

    def _predict_proba(self, X):
        batch = operations.interval_batch(self.core_, self._features(X))
        return IntervalDistribution.from_native(
            batch, index=getattr(X, "index", pd.RangeIndex(len(X))), columns=self._y_columns
        )

    def _check_X(self, X, return_metadata=False):
        return super()._check_X(_in_fitted_column_order(X, self), return_metadata=return_metadata)

    def predict_marginal(self, X, *, over, reference=None, reference_sample_weights=None):
        """Return a target distribution conditioned on the observed features.

        Supply the observed feature columns in a DataFrame. At each split on
        a feature listed in ``over``, traversal follows both children. With a
        reference, mix the full forecasts of matching rows using positional
        reference weights (equal by default).
        """
        self.check_is_fitted()
        over = marginal_features(self, X, over)
        if reference is not None:
            return super().predict_marginal(
                X, over=over, reference=reference,
                reference_sample_weights=reference_sample_weights,
            )
        if reference_sample_weights is not None:
            raise ValueError("reference_sample_weights requires a reference")
        features, index, over = _prepare_marginal_features(
            X, over, getattr(self, "_categorical_metadata", None), _prepare_regression_features
        )
        features = query_frame(self, features)
        over = [self._feature_aliases.get(name, name) for name in over]
        batch = operations.interval_batch(self.core_, features, over=over)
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

    _core_type = core.PartitionTree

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
        leaf_smoothing_lambda=0.0,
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
        leaf_smoothing_lambda : float, default=0.0
            Nonnegative pseudo-count shrinking leaf masses toward the target reference.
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
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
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

    def apply_x(self, X):
        """Return the leaves reachable by each feature row."""
        features = self._features(X)
        return operations.apply_x(self.core_, features)

    def apply_xy(self, X, y):
        """Return the leaf assignments for paired feature and outcome rows."""
        features = self._features(X)
        y_df = _coerce_target_dataframe(y)
        if len(y_df.columns) != len(self._y_columns):
            raise ValueError(f"y has {len(y_df.columns)} column(s), expected {len(self._y_columns)}")
        y_df.columns = list(self.core_.target_schema_)
        targets = prepare_query(PTFrame(y_df.astype(float)), self.core_.target_schema_)
        return operations.apply_xy(self.core_, features, targets)

    def get_leaves_info(self):
        """Return the fitted tree's leaf descriptions."""
        self.check_is_fitted()
        return public_leaf_info(self)

    def get_feature_importances(self, normalize: bool = True) -> dict:
        """Return feature scores ordered by cumulative split gain."""
        self.check_is_fitted()
        scores = operations.feature_importances(self.core_, normalize=normalize)
        names = {alias: name for name, alias in self._feature_aliases.items()}
        return {names.get(name, name): score for name, score in scores.items()}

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

    _core_type = core.PartitionForest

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
        leaf_smoothing_lambda=0.0,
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
        leaf_smoothing_lambda : float, default=0.0
            Nonnegative pseudo-count shrinking leaf masses toward the target reference.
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
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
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
