"""Partition estimators with explicit native training parameters."""

from typing import Self

import pyo3_partition_tree as native
from pyo3_partition_tree import PTFrame

from .base import BasePartitionEstimator, _WeightedEstimator


def _outcome_tags(backend):
    """Expose Rust capabilities as copyable, deterministic skbase tags."""
    capabilities = backend.capabilities
    return {
        "capability:target_domains": sorted(capabilities.target_domains),
        "capability:outcome_forms": sorted(form.value for form in capabilities.outcomes),
    }


_BALANCING_TAGS = {
    "capability:unconditional": False,
    "distribution:reference": "empirical",
}


class PartitionTree(_WeightedEstimator):
    """Estimate a joint outcome distribution with a partition tree."""

    _native_estimator = native.PyPartitionTree
    _tags = _outcome_tags(_native_estimator)

    def __init__(
        self,
        *,
        max_leaves=None,
        boundaries_expansion_factor=0.1,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.0,
        max_depth=None,
        min_samples_split=2.0,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        seed=None,
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        split_selection="max_gain",
        leaf_smoothing_lambda=0.0,
    ):
        self.max_leaves = max_leaves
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
        self.seed = seed
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.split_selection = split_selection
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return {"seed": 7}


class PartitionForest(_WeightedEstimator):
    """Average the conditional distributions from a forest of partition trees."""

    _native_estimator = native.PyPartitionForest
    _tags = _outcome_tags(_native_estimator)

    def __init__(
        self,
        *,
        n_estimators=100,
        max_leaves=None,
        boundaries_expansion_factor=0.1,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.0,
        max_depth=None,
        min_samples_split=2.0,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        x_split_backend="histogram",
        x_max_bins=256,
        loss=None,
        seed=None,
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        split_selection="max_gain",
        leaf_smoothing_lambda=0.0,
    ):
        self.n_estimators = n_estimators
        self.max_leaves = max_leaves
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
        self.seed = seed
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.split_selection = split_selection
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return {"n_estimators": 3, "seed": 7}


class BalancingPartitionTree(_WeightedEstimator):
    """Estimate conditional probabilities relative to the empirical target marginal."""

    _native_estimator = native.PyBalancingPartitionTree
    _tags = {**_outcome_tags(_native_estimator), **_BALANCING_TAGS}

    def __init__(
        self,
        *,
        max_exploration_rounds=2,
        min_samples_xy=0.0,
        min_gain=0.0,
        max_depth=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        seed=None,
        max_leaves=None,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=0.0,
        loss=None,
        x_max_bins=256,
        y_max_bins=256,
        normalization="conditional",
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        split_selection="max_gain",
    ):
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.seed = seed
        self.max_leaves = max_leaves
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_samples_split = min_samples_split
        self.loss = loss
        self.x_max_bins = x_max_bins
        self.y_max_bins = y_max_bins
        self.normalization = normalization
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.split_selection = split_selection
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return {"seed": 7}


class BalancingPartitionForest(_WeightedEstimator):
    """Average normalized balancing tree predictions over a shared outcome reference."""

    _native_estimator = native.PyBalancingPartitionForest
    _tags = {**_outcome_tags(_native_estimator), **_BALANCING_TAGS}

    def __init__(
        self,
        *,
        n_estimators=100,
        max_exploration_rounds=2,
        min_samples_xy=0.0,
        min_gain=0.0,
        max_depth=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=True,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        seed=None,
        max_leaves=None,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_samples_split=0.0,
        loss=None,
        x_max_bins=256,
        y_max_bins=256,
        normalization="conditional",
        mean="arithmetic",
        max_x_splits=None,
        max_y_splits=None,
        n_jobs=None,
        split_selection="max_gain",
    ):
        self.n_estimators = n_estimators
        self.max_exploration_rounds = max_exploration_rounds
        self.min_samples_xy = min_samples_xy
        self.min_gain = min_gain
        self.max_depth = max_depth
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.seed = seed
        self.max_leaves = max_leaves
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_samples_split = min_samples_split
        self.loss = loss
        self.x_max_bins = x_max_bins
        self.y_max_bins = y_max_bins
        self.normalization = normalization
        self.mean = mean
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.split_selection = split_selection
        super().__init__()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return {"n_estimators": 3, "seed": 7}


class FlowPartitionTree(BasePartitionEstimator):
    """Fit one continuous outcome observed as points, bounded intervals or grid readings."""

    _native_estimator = native.PyFlowPartitionTree
    _tags = {**_outcome_tags(_native_estimator), "capability:external_validation": True}

    def __init__(
        self,
        *,
        n_rounds=10000,
        learning_rate=0.1,
        leaf_smoothing_lambda=0.0,
        base_cdf="affine",
        base_cdf_knots=64,
        boundaries_expansion_factor=0.05,
        max_depth=4,
        max_leaves=None,
        min_samples_xy=0.0,
        min_samples_x=1.0,
        min_samples_y=1.0,
        min_gain=0.0,
        min_volume_fraction=0.0,
        validation_fraction=0.15,
        early_stopping_rounds=200,
        refit=False,
        seed=None,
        row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=False,
        col_subsample_per_node=None,
        max_candidate_split_points=None,
        min_samples_split=2.0,
        x_split_backend="histogram",
        x_max_bins=256,
        n_members=5,
        n_exhaustive_members=1,
        validation_criterion="nll",
        objective="nll",
        leaf_density_floor=0.0,
        split_gain_mode="unconstrained",
        max_x_splits=None,
        max_y_splits=None,
        member_pair_budget=32,
        n_jobs=None,
        col_subsample_per_tree=None,
        split_selection="max_gain",
    ):
        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
        self.base_cdf = base_cdf
        self.base_cdf_knots = base_cdf_knots
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.validation_fraction = validation_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.refit = refit
        self.seed = seed
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.col_subsample_per_node = col_subsample_per_node
        self.max_candidate_split_points = max_candidate_split_points
        self.min_samples_split = min_samples_split
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.n_members = n_members
        self.n_exhaustive_members = n_exhaustive_members
        self.validation_criterion = validation_criterion
        self.objective = objective
        self.leaf_density_floor = leaf_density_floor
        self.split_gain_mode = split_gain_mode
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.member_pair_budget = member_pair_budget
        self.n_jobs = n_jobs
        self.col_subsample_per_tree = col_subsample_per_tree
        self.split_selection = split_selection
        super().__init__()

    def fit(self, X: PTFrame, Y: PTFrame, *, X_val=None, Y_val=None) -> Self:
        """Fit with an optional matched pair of external validation frames."""
        return self._fit_frames(X, Y, X_val=X_val, Y_val=Y_val)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return {"n_rounds": 2, "n_members": 1, "seed": 7}
