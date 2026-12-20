"""Stabilized treatment-density estimators backed by balancing trees and forests."""

from partitiontree import PTFrame, TARGET_PREFIX, core
from partitiontree.skcausal._native_input import NativeDensityInputs
from partitiontree._distribution import PiecewiseDistribution, TreatmentDistributions
from partitiontree._marginal import prepare_reference
from partitiontree._adapter import (
    make_core, training_frames, query_frame, marginal_features, public_distributions, _rename,
)
from partitiontree.core._operations import (
    _call_with_pyo3_panic_translation, conditional_batch, density_ratio, row_distributions,
)
from partitiontree._balancing import _canonicalize_dtype_overrides

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from sklearn.exceptions import NotFittedError
from skcausal.density.base import BaseDensityEstimator

from partitiontree.utils import (
    _prepare_density_feature_prediction_data,
    _prepare_density_prediction_data,
    _prepare_density_training_data,
)


_DENSITY_TAGS = {
    "backend": "pandas",
    "capability:t_type": ["continuous", "categorical"],
    "capability:multidimensional_treatment": True,
    "density_kind": "stabilized",
    "soft_dependencies": [],
}


def _pandas_density_input(frame):
    if isinstance(frame, pl.DataFrame):
        # Preserve nullable integers and booleans; decode dictionaries as categories.
        return frame.to_pandas(
            types_mapper=lambda dtype: (
                pd.ArrowDtype(dtype) if pa.types.is_integer(dtype) or pa.types.is_boolean(dtype) else None
            )
        )
    return frame


class _BalancingDensityMixin(NativeDensityInputs):
    """Shared input preparation and prediction for the balancing estimators."""

    def _check_core_fitted(self):
        if not hasattr(self, "core_"):
            raise NotFittedError(f"{type(self).__name__} must be fitted before prediction")

    def _check_and_transform(self, X, t, is_fit=False):
        if not is_fit:
            self._check_core_fitted()
        return super()._check_and_transform(X, _pandas_density_input(t), is_fit=is_fit)

    def _check_and_transform_X(self, X, is_fit=False):
        return super()._check_and_transform_X(_pandas_density_input(X), is_fit=is_fit)

    def _fit(self, X: pd.DataFrame, t: pd.DataFrame):
        (
            features,
            treatments,
            x_categories,
            t_categories,
        ) = _prepare_density_training_data(X, t, self.dtype_overrides)
        features, treatments = training_frames(self, features, treatments, treatments.columns)
        estimator = make_core(self, len(X))
        _call_with_pyo3_panic_translation(estimator.fit, features, treatments)
        self.min_samples_x_ = estimator.min_samples_x
        self._X_category_metadata = x_categories
        self._t_category_metadata = t_categories
        self._t_public_names = {
            TARGET_PREFIX + native: public
            for native, public in zip(treatments.columns, t.columns, strict=True)
        }
        self._t_public_categories = {}
        for name in t.columns:
            if str(name) in t_categories:
                native = isinstance(t, PTFrame)
                labels = t_categories[name] if native else pd.Categorical(t[name]).categories
                self._t_public_categories[TARGET_PREFIX + self._target_aliases.get(str(name), str(name))] = {
                    (str(value).lower() if isinstance(value, (bool, np.bool_)) else str(value)): value
                    for value in labels
                }
        self.core_ = estimator
        self._is_fitted = True
        return self

    def _prepare_prediction_frames(self, X: pd.DataFrame, t: pd.DataFrame):
        return _prepare_density_prediction_data(
            X, t, self._X_category_metadata, self._t_category_metadata
        )

    def _predict_density(self, X: pd.DataFrame, t: pd.DataFrame) -> np.ndarray:
        features, treatments = self._prepare_prediction_frames(X, t)
        values = density_ratio(self.core_, query_frame(self, features), _rename(treatments, self._target_aliases))
        return np.asarray(values, dtype=float).reshape(-1, 1)

    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Return normalized treatment laws for the supplied covariate reference."""
        self._check_core_fitted()
        over = marginal_features(self, X, over)
        full, groups, query_groups, _ = prepare_reference(X, over, reference, reference_sample_weights)
        features = _prepare_density_feature_prediction_data(full, self._X_category_metadata)
        batch = conditional_batch(self.core_, query_frame(self, features)).weighted_mixture(groups, query_groups)
        return TreatmentDistributions(public_distributions(self, batch), self._t_category_metadata)

    def predict_proba(self, X: pd.DataFrame):
        """Return one piecewise density-ratio distribution per feature row."""
        self._check_core_fitted()
        X = self._check_and_transform_X(X, is_fit=False)
        features = _prepare_density_feature_prediction_data(
            X, self._X_category_metadata
        )
        return [
            PiecewiseDistribution(law, self._t_public_names, self._t_public_categories)
            for law in row_distributions(self.core_, query_frame(self, features))
        ]


class BalancingPartitionTreeDensity(
    _BalancingDensityMixin, BaseDensityEstimator
):
    """Stabilized density ratio estimated with one balancing partition tree.

    ``loss="density_ratio_mise"`` fits the forward treatment density ratio
    by least squares. ``loss="inverse_weight_mise"`` fits inverse cell weights
    by least squares. ``None`` uses mutual information. All three objectives
    use the selected normalization at prediction time.

    ``min_samples_x`` accepts a non-negative finite number or a sample-size rule.
    The default is 1.0. ``"sqrt"`` resolves to the square root of the full training
    row count before subsampling; numbers are absolute X-marginal mass
    thresholds. The fitted threshold is available as ``min_samples_x_``.

    ``x_max_bins`` and ``y_max_bins`` default to 256 bins per ordered numeric
    coordinate. ``None`` uses exact thresholds; an integer in ``[2, 65535]``
    uses deterministic histogram boundaries. Categorical coordinates remain
    exact.

    ``normalization="conditional"`` (default) normalizes each tree for every
    X against the full-training empirical treatment marginal. ``"none"``
    returns raw leaf ratios with the same reference; forests average these
    member ratios. Raw piecewise predictions need not integrate to one, and
    their moments and category masses are unnormalized. Undetermined cells
    and targets outside fitted support retain the unit-ratio convention.

    ``split_selection="max_gain"`` chooses the highest admitted gain.
    ``"uniform"`` samples an admitted split during exploitation.

    The sample minima accept counts or ``"sqrt"``, ``"log"``, ``"log2"``
    and ``"log10"``. Python uses the full fitting row count. For
    ``row_subsampling_per_tree``, Python converts the named count to a
    fraction, with a minimum of one row.
    """

    _core_type = core.BalancingPartitionTree

    _tags = _DENSITY_TAGS

    def __init__(
        self,
        max_exploration_rounds=2,
        min_samples_xy=0.0,
        min_gain=0.0,
        max_depth=None,
        max_leaves=None,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=0.0,
        loss=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        random_state=None,
        dtype_overrides=None,
        x_max_bins=256,
        y_max_bins=256,
        normalization="conditional",
        max_x_splits="sqrt2",
        max_y_splits="sqrt4",
        n_jobs=None,
        split_selection="max_gain",
    ):
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.split_selection = split_selection
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_samples_split = min_samples_split
        self.loss = loss
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.random_state = random_state
        self.dtype_overrides = _canonicalize_dtype_overrides(dtype_overrides)
        self.x_max_bins = x_max_bins
        self.normalization = normalization
        self.y_max_bins = y_max_bins
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [{"max_leaves": 4, "random_state": 0}]


class BalancingPartitionForestDensity(
    _BalancingDensityMixin, BaseDensityEstimator
):
    """Stabilized density ratio estimated by a balancing partition forest.

    ``mean`` selects the pointwise mean of member density ratios:
    ``"arithmetic"`` (default), ``"geometric"``, or ``"harmonic"``. It applies
    after each member's normalization. Geometric and harmonic means are zero
    if any member ratio is zero and need not integrate to one, even with
    ``normalization="conditional"``.
    Their piecewise predictions require the common refinement of member cells.

    ``loss="density_ratio_mise"`` fits the forward treatment density ratio
    by least squares. ``loss="inverse_weight_mise"`` fits inverse cell weights
    by least squares. ``None`` uses mutual information. All three objectives
    use the selected normalization at prediction time.

    ``min_samples_x`` accepts a non-negative finite number or a sample-size rule.
    The default is 1.0. ``"sqrt"`` resolves once to the square root of the full
    training row count, shared across bootstrap members; numbers are absolute
    X-marginal mass thresholds. The fitted value is ``min_samples_x_``.

    ``x_max_bins`` and ``y_max_bins`` default to 256 for ordered numeric
    coordinates. Set either to ``None`` for exact search on that side. The forest
    fits bins once on the full training data and shares them across members.
    Categorical coordinates remain exact.

    ``normalization="conditional"`` (default) normalizes each tree for every
    X against the full-training empirical treatment marginal. ``"none"``
    returns raw leaf ratios with the same reference; forests average these
    member ratios. ``"xy"`` aggregates raw member ratios, then scales the
    forest ratio by the mean inverse ratio on the full training pairs, so
    the final inverse weights have empirical mean one. The fitted scale is
    reused for all queries and respects training sample weights. A zero ratio
    on a positive-weight training pair makes XY normalization undefined and
    raises an error. For harmonic averaging of inverse weights, use
    ``mean="arithmetic", normalization="xy"``.
    Piecewise predictions with ``"none"`` or ``"xy"`` need not integrate to
    one against the treatment marginal; their moments and category masses
    are unnormalized. Targets outside fitted support retain the unit ratio.

    ``split_selection="max_gain"`` chooses the highest admitted gain.
    ``"uniform"`` samples an admitted split during exploitation.

    The sample minima accept counts or ``"sqrt"``, ``"log"``, ``"log2"``
    and ``"log10"``. Python uses the full fitting row count. For
    ``row_subsampling_per_tree``, Python converts the named count to a
    fraction, with a minimum of one row.
    """

    _core_type = core.BalancingPartitionForest

    _tags = _DENSITY_TAGS

    def __init__(
        self,
        n_estimators=100,
        max_exploration_rounds=2,
        min_samples_xy=0.0,
        min_gain=0.0,
        max_depth=None,
        max_leaves=None,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=0.0,
        loss=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        random_state=None,
        dtype_overrides=None,
        x_max_bins=256,
        y_max_bins=256,
        normalization="conditional",
        mean="arithmetic",
        max_x_splits="sqrt2",
        max_y_splits="sqrt4",
        n_jobs=None,
        split_selection="max_gain",
    ):
        self.n_estimators = n_estimators
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.split_selection = split_selection
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_samples_split = min_samples_split
        self.loss = loss
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.random_state = random_state
        self.dtype_overrides = _canonicalize_dtype_overrides(dtype_overrides)
        self.x_max_bins = x_max_bins
        self.normalization = normalization
        self.mean = mean
        self.y_max_bins = y_max_bins
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [{"n_estimators": 3, "max_leaves": 4, "random_state": 0}]
