"""Stabilized treatment-density estimators backed by mutual-information trees."""

import sys
from partition_tree import TARGET_PREFIX
from partition_tree._distribution import PiecewiseDistribution, TreatmentDistributions
from partition_tree._marginal import prepare_reference
from partition_tree._sample_sizes import resolve_sample_size, resolve_split_limit
from partition_tree._partition_pickle import PartitionArtifactMixin
from partition_tree._balancing import (
    _canonicalize_dtype_overrides,
    _materialize_dtype_overrides,
)

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from sklearn.exceptions import NotFittedError
from pyo3_partition_tree import (
    PyBalancingPartitionForest,
    PyBalancingPartitionTree,
)
from skcausal.density.base import BaseDensityEstimator

from partition_tree.utils import (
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


def _check_polars_integer_columns(frame):
    unsupported = [
        name
        for name, dtype in frame.schema.items()
        if dtype.is_integer() and dtype not in (pl.Int32, pl.Int64)
    ]
    if unsupported:
        raise ValueError(f"Balancing density integer columns must be Int32 or Int64: {unsupported}")


def _pandas_density_input(frame):
    if isinstance(frame, pl.DataFrame):
        _check_polars_integer_columns(frame)
        # Preserve nullable integers and booleans; decode dictionaries as categories.
        return frame.to_pandas(
            types_mapper=lambda dtype: (
                pd.ArrowDtype(dtype) if dtype in (pa.int32(), pa.int64(), pa.bool_()) else None
            )
        )
    return frame


class _MutualInformationDensityMixin:
    """Shared input preparation and PyO3 delegation for MI densities."""

    def _check_backend_fitted(self):
        if not hasattr(self, "estimator_"):
            raise NotFittedError(f"{type(self).__name__} must be fitted before prediction")

    def _check_and_transform(self, X, t, is_fit=False):
        if not is_fit:
            self._check_backend_fitted()
        return super()._check_and_transform(X, _pandas_density_input(t), is_fit=is_fit)

    def _check_and_transform_X(self, X, is_fit=False):
        return super()._check_and_transform_X(_pandas_density_input(X), is_fit=is_fit)

    @property
    def _resolved_max_depth(self):
        return sys.maxsize if self.max_depth is None else self.max_depth

    def _fit(self, X: pd.DataFrame, t: pd.DataFrame):
        self.min_samples_x_ = resolve_sample_size(self.min_samples_x, len(X), "min_samples_x")
        (
            X_pol,
            t_pol,
            x_categories,
            t_categories,
            resolved,
        ) = _prepare_density_training_data(X, t, self.dtype_overrides)
        estimator = self._make_backend(resolved, len(X))
        estimator.fit(X_pol, t_pol, None)
        self._X_category_metadata = x_categories
        self._t_category_metadata = t_categories
        self._t_public_names = {TARGET_PREFIX + str(name): name for name in t.columns}
        self._t_public_categories = {
            TARGET_PREFIX + str(name): {
                str(value): value for value in pd.Categorical(t[name]).categories
            }
            for name in t.columns if str(name) in t_categories
        }
        self.estimator_ = estimator
        self._is_fitted = True
        return self

    def _prepare_prediction_frames(self, X: pd.DataFrame, t: pd.DataFrame):
        return _prepare_density_prediction_data(
            X, t, self._X_category_metadata, self._t_category_metadata
        )

    def _predict_density(self, X: pd.DataFrame, t: pd.DataFrame) -> np.ndarray:
        X_pol, t_pol = self._prepare_prediction_frames(X, t)
        values = self.estimator_.predict_density_ratio(X_pol, t_pol)
        return np.asarray(values, dtype=float).reshape(-1, 1)

    def predict_marginal(self, X, *, over, reference, reference_sample_weights=None):
        """Return normalized treatment laws for the supplied covariate reference."""
        self._check_backend_fitted()
        if isinstance(reference, pl.DataFrame):
            _check_polars_integer_columns(reference)
        full, groups, query_groups, _ = prepare_reference(X, over, reference, reference_sample_weights)
        features = _prepare_density_feature_prediction_data(full, self._X_category_metadata)
        batch = self.estimator_.predict_distribution(features).weighted_mixture(groups, query_groups)
        return TreatmentDistributions(batch, self._t_category_metadata)

    def predict_proba(self, X: pd.DataFrame):
        """Return one piecewise density-ratio distribution per feature row."""
        self._check_backend_fitted()
        X = self._check_and_transform_X(X, is_fit=False)
        X_pol = _prepare_density_feature_prediction_data(
            X, self._X_category_metadata
        )
        return [
            PiecewiseDistribution(law, self._t_public_names, self._t_public_categories)
            for law in self.estimator_.predict_proba(X_pol)
        ]


class BalancingPartitionTreeDensity(
    PartitionArtifactMixin, _MutualInformationDensityMixin, BaseDensityEstimator
):
    """Stabilized density ratio estimated with one mutual-information tree.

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

    The sample minima accept counts or ``"sqrt"``, ``"log"``, ``"log2"``
    and ``"log10"``. Python uses the full fitting row count. For
    ``row_subsampling_per_tree``, Python converts the named count to a
    fraction, with a minimum of one row.
    """

    _artifact_adapter = "skcausal.balancing.tree.density"
    _artifact_backend = "estimator_"

    _tags = _DENSITY_TAGS
    # Persisted unfitted estimator metadata may omit this optional parameter.
    normalization = "conditional"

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
    ):
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.max_leaves = max_leaves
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

    def _make_backend(self, resolved_dtype_overrides, n_samples):
        return PyBalancingPartitionTree(
            max_exploration_rounds=self.max_exploration_rounds,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_samples, "min_samples_xy"),
            min_gain=self.min_gain,
            max_depth=self._resolved_max_depth,
            max_leaves=self.max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            min_samples_x=self.min_samples_x_,
            min_samples_y=resolve_sample_size(self.min_samples_y, n_samples, "min_samples_y"),
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_samples, "min_samples_split"
            ),
            loss=self.loss,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_samples, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node=self.col_subsample_per_node,
            max_candidate_split_points=self.max_candidate_split_points,
            seed=self.random_state,
            dtype_overrides=_materialize_dtype_overrides(resolved_dtype_overrides),
            x_max_bins=self.x_max_bins,
            y_max_bins=self.y_max_bins,
            normalization=self.normalization,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [{"max_leaves": 4, "random_state": 0}]


class BalancingPartitionForestDensity(
    PartitionArtifactMixin, _MutualInformationDensityMixin, BaseDensityEstimator
):
    """Stabilized density ratio estimated by a mutual-information forest.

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

    The sample minima accept counts or ``"sqrt"``, ``"log"``, ``"log2"``
    and ``"log10"``. Python uses the full fitting row count. For
    ``row_subsampling_per_tree``, Python converts the named count to a
    fraction, with a minimum of one row.
    """

    _artifact_adapter = "skcausal.balancing.forest.density"
    _artifact_backend = "estimator_"

    _tags = _DENSITY_TAGS
    # Persisted estimator metadata may omit these optional parameters.
    normalization = "conditional"
    mean = "arithmetic"
    max_x_splits = "sqrt2"
    max_y_splits = "sqrt4"
    n_jobs = None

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
    ):
        self.n_estimators = n_estimators
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.max_leaves = max_leaves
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

    def _make_backend(self, resolved_dtype_overrides, n_samples):
        return PyBalancingPartitionForest(
            n_estimators=self.n_estimators,
            max_exploration_rounds=self.max_exploration_rounds,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_samples, "min_samples_xy"),
            min_gain=self.min_gain,
            max_depth=self._resolved_max_depth,
            max_leaves=self.max_leaves,
            max_x_splits=resolve_split_limit(self.max_x_splits, n_samples, "max_x_splits"),
            max_y_splits=resolve_split_limit(self.max_y_splits, n_samples, "max_y_splits"),
            n_jobs=self.n_jobs,
            min_samples_x=self.min_samples_x_,
            min_samples_y=resolve_sample_size(self.min_samples_y, n_samples, "min_samples_y"),
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_samples, "min_samples_split"
            ),
            loss=self.loss,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_samples, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node=self.col_subsample_per_node,
            max_candidate_split_points=self.max_candidate_split_points,
            seed=self.random_state,
            dtype_overrides=_materialize_dtype_overrides(resolved_dtype_overrides),
            x_max_bins=self.x_max_bins,
            y_max_bins=self.y_max_bins,
            normalization=self.normalization,
            mean=self.mean,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [{"n_estimators": 3, "max_leaves": 4, "random_state": 0}]


# Persisted skcausal forests resolve their wrapper in this module.
MutualInformationPartitionForestDensity = BalancingPartitionForestDensity
