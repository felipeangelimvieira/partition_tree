"""Scikit-learn wrapper around :class:`pyo3_partition_tree.PyFlowPartitionTree`.

Flow fits conditional CDF layers for one continuous target observed as
points, bounded intervals or grid readings. It uses the data preparation helpers in
:mod:`partitiontree.utils`.
"""
from __future__ import annotations


from collections.abc import Mapping
from typing import Optional

import numpy as np
import pandas as pd
from pyo3_partition_tree import PyFlowPartitionTree
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .._partition_pickle import FlowArtifactMixin
from .._distribution import PiecewiseDistribution
from ..core._operations import _call_with_pyo3_panic_translation
from ..utils import (
    _validate_outcome_frames,
    _prepare_regression_features,
    _prepare_regression_training_data,
    _prepare_regression_validation_data,
    _validate_flow_dtype_overrides,
    _validate_flow_dtype_override_name_collisions,
    _target_override_names,
)


from partitiontree import core
from partitiontree._marginal import ReferenceRegressorMixin
from partitiontree._sample_sizes import resolve_sample_size

class FlowPartitionTreeRegressor(ReferenceRegressorMixin, FlowArtifactMixin, RegressorMixin, BaseEstimator):
    """Stacked-flow partition-tree regressor for a scalar outcome.

    For bounded measurements, pass a continuous ``PTFrame`` interval column
    with an affine base. A closed singleton represents an exact measurement.
    Use ``validation_criterion="nll"`` when validation includes ranges.

    Targets are continuous by default. Use ``dtype_overrides`` to set or infer
    a quantized outcome lattice. Fitted layer diagnostics are member-major.
    """

    _core_type = core.FlowPartitionTree

    _artifact_adapter = "sklearn.flow.regressor"
    _artifact_backend = "partition_tree_"

    def __init__(
        self,
        n_rounds: int = 1000,
        learning_rate: float | dict = 0.3,
        leaf_smoothing_lambda: float = 1.0,
        base_cdf: str = "affine",
        base_cdf_knots: int = 16,
        boundaries_expansion_factor: float = 0.2,
        max_depth: Optional[int] = None,
        max_leaves: Optional[int] = 32,
        min_samples_xy: float | str = 0.0,
        min_samples_x: float | str = 0.5,
        min_samples_y: float | str = 0.0,
        min_gain: float = 1e-9,
        min_volume_fraction: float = 0.01,
        validation_fraction: Optional[float | str] = 0.2,
        early_stopping_rounds: Optional[int] = 30,
        random_state: Optional[int] = None,
        x_split_backend: str = "histogram",
        x_max_bins: int = 256,
        n_members: int = 9,
        n_exhaustive_members: int = 1,
        dtype_overrides=None,
        validation_criterion: str = "crps",
        objective="nll",
        leaf_density_floor: float = 0.0,
        split_gain_mode: str = "unconstrained",
        max_x_splits: Optional[int] = None,
        max_y_splits: Optional[int] = None,
        member_pair_budget: Optional[int] = 4,
        n_jobs=None,
        col_subsample_per_tree=None,
        col_subsample_per_node=0.8,
        row_subsampling_per_tree=0.8,
        row_subsampling_per_tree_with_replacement=False,
        max_candidate_split_points=None,
        min_samples_split=50.0,
        split_selection="max_gain",
    ):
        """Initialize flow-partition-tree hyperparameters.

        Parameters
        ----------
        n_rounds : int, default=1000
            Number of stacked flow layers to fit.
        learning_rate : float | dict, default=0.3
            Positive fixed rate, or a cosine/exponential schedule dictionary.
            Cosine schedules have exactly the shape
            ``{"kind": "cosine", "initial": float, "final": float}`` and use
            the configured ``n_rounds`` horizon, so when ``n_rounds > 1`` the
            last configured round reaches ``final`` even when validation
            retains a shorter prefix.
            When ``n_rounds == 1``, the sole layer uses ``initial`` and does
            not reach ``final``.
            Exponential schedules have exactly the shape
            ``{"kind": "exponential", "initial": float, "decay": float}``;
            round ``t`` uses ``initial * decay**t``.
            Every realized rate must be at most 1.0. Any realized rate equal
            to 1.0 requires a positive ``leaf_smoothing_lambda``, a positive
            ``leaf_density_floor``, or ``min_samples_xy >= 1``.
        leaf_smoothing_lambda : float, default=1.0
            Bayesian pseudo-count added to both observed and reference leaf mass.
        leaf_density_floor : float, default=0.0
            Post-hoc lower bound on segment density, applied after Bayesian smoothing
            and before conditional normalization.
        split_gain_mode : {"unconstrained", "smoothing_aware", "learning_rate_aware", "realized"}, default="unconstrained"
            Cell-local candidate scoring mode. ``smoothing_aware`` uses the Bayesian-
            smoothed leaf density, ``learning_rate_aware`` uses the round's linearly
            damped raw density, and ``realized`` accounts for both effects. Every aware
            mode supports only ``objective="nll"`` or ``"mise"``.
        base_cdf : {"marginal", "marginal_expanded", "affine"}, default="affine"
            For continuous targets, ``"affine"`` uses a uniform law and the
            marginal bases use empirical CDFs. Quantized targets start from a
            uniform law on the fitted lattice.
        base_cdf_knots : int, default=16
            Number of knots used to represent the marginal base CDFs.
        boundaries_expansion_factor : float, default=0.2
            Expansion factor for the automatic outcome domain. The continuous
            ``"affine"`` and ``"marginal_expanded"`` base CDFs expand support
            beyond the observed target range; ``"marginal"`` uses the observed
            target support. ``"marginal_expanded"`` preserves retained empirical
            quantile probability levels. For quantized targets, the factor pads
            the fitted lattice domain.
        max_depth : int or None, default=None
            Maximum tree depth per layer. ``None`` leaves depth unbounded.
        max_leaves : int or None, default=32
            Maximum number of leaves per layer. ``None`` maps to an internal
            large cap.
        max_x_splits : int or None, default=None
            Maximum feature-side splits per layer. ``None`` disables this
            separate split-kind cap.
        max_y_splits : int or None, default=None
            Maximum target-side splits per layer. ``None`` disables this
            separate split-kind cap.
        min_samples_xy : float or str, default=0.0
            Lower bound on child mass in each node (joint x/y criterion).
        min_samples_x : float or str, default=0.5
            Lower bound on the x-only child mass.
        min_samples_y : float or str, default=0.0
            Lower bound on the y-only child mass.
        min_gain : float, default=1e-9
            Minimum gain required for a split, on the selected objective's
            raw scale.
        min_volume_fraction : float, default=0.01
            Minimum fraction of the continuous working outcome domain each child must cover.
        validation_fraction : float or str or None, default=0.2
            Fractional holdouts must be below 0.5. A nonempty holdout has at
            least one row. With patience and no explicit holdout, None reserves 15%.
            Fractional holdouts share the training outcome base and histogram
            setup. Explicit validation rows use the training-fitted setup.
        validation_criterion : {"nll", "mae", "crps"}, default="crps"
            Score used for member-local validation model selection. ``"nll"`` is
            cumulative mean unit-space negative log likelihood. It scores
            intervals by their probability. ``"mae"`` is exact
            median absolute error in original target units. ``"crps"`` is the fixed
            ten-quantile midpoint approximation to CRPS in original target units.
        objective : {"nll", "mise", "hellinger", "jensen-shannon"} or dict, default="nll"
            Split-gain objective. Tunable skew-KL uses exactly
            ``{"kind": "skew-kl", "weight": w}``. ``min_gain`` is measured
            on the selected objective's raw scale.
        early_stopping_rounds : int or None, default=30
            Per-member patience. Retain the earliest best prefix when patience
            is set. Without patience, retain every fitted layer. Validation
            histories include every attempted score.
        row_subsampling_per_tree : float, str or None, default=0.8
            Fraction of training rows drawn at the root of each layer.
        row_subsampling_per_tree_with_replacement : bool, default=False
            Whether layer row sampling draws with replacement.
        max_candidate_split_points : int or None, default=None
            Cap on candidate thresholds considered per split search.
        min_samples_split : float or str, default=50.0
            Minimum parent support required to attempt a split.
        col_subsample_per_tree : float or None, default=None
            Fraction of X columns sampled for each tree. Counts round up.
        col_subsample_per_node : float or None, default=0.8
            Fraction of the tree’s X columns sampled for each node. Counts round up.
        random_state : int or None, default=None
            Seed for stochastic components.
        split_selection : {"max_gain", "uniform"}, default="max_gain"
            Choose the largest gain or sample uniformly among admitted splits.
        x_split_backend : {"exact", "histogram"}, default="histogram"
            X-split search backend. ``"histogram"`` affects ordered numeric X
            features only, using approximately equal-frequency bins fitted
            before tree growth from all supplied rows, including the validation
            holdout; categorical X and all Y splits remain exact.
        x_max_bins : int, default=256
            Maximum number of bins per ordered numeric X feature when
            ``x_split_backend="histogram"``.
        n_members : int, default=9
            Number of complete flow members. Cost grows linearly with member
            count.
        n_exhaustive_members : int, default=1
            How many of the members use exhaustive target candidates; the
            remaining ``n_members - n_exhaustive_members`` use random pairs and
            decorrelated seeds. Must not exceed ``n_members``; ``0`` makes every
            member a random-pair member. Exhaustive members are decorrelated
            only by row or column sampling, so without sampling they are
            identical fits.
        member_pair_budget : int or None, default=4
            Maximum target cuts per node in random-pair members. Continuous
            targets use midpoints of paired observations. Quantized targets
            pair observations without replacement and draw one value
            uniformly from each projected interval within the node. Each
            pair proposes its midpoint, which can fall inside a bin.
            Small samples, ties and candidate caps can reduce the count.
            Sampling is reproducible with ``random_state``. ``None`` uses
            exhaustive target candidates for every member.
        dtype_overrides : mapping, "auto", or None, default=None
            Use ``{target_name: Domain.quantized_continuous(resolution)}`` for an
            explicit width. Use ``"auto"`` for the target, or as a mapping value
            for a named column, to infer a width from repeated bin occupancy.

        Notes
        -----
        Python resolves ``"sqrt"``, ``"log"`` (natural log), ``"log2"`` and
        ``"log10"`` against the fitting row count before sampling or holdout.
        A rule on a minimum gives a count. A rule on a sampling or validation
        fraction gives a count divided by the fitting row count, with a
        minimum of one row. Numeric inputs retain their count or fraction units.
        The sklearn and skpro Flow constructors expose the same options and
        defaults. Row sampling, depth and leaf limits apply to each layer.
        ``n_rounds`` counts layers per member. The learning rate damps the
        transport layer, and the volume floor uses the working outcome domain
        in transformed coordinates. Each layer rounds its row draw count down,
        with at least one draw when sampling is enabled.
        """
        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.leaf_smoothing_lambda = leaf_smoothing_lambda
        self.base_cdf = base_cdf
        self.base_cdf_knots = base_cdf_knots
        self.boundaries_expansion_factor = boundaries_expansion_factor
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.split_selection = split_selection
        self.max_x_splits = max_x_splits
        self.max_y_splits = max_y_splits
        self.n_jobs = n_jobs
        self.min_samples_xy = min_samples_xy
        self.min_samples_x = min_samples_x
        self.min_samples_y = min_samples_y
        self.min_gain = min_gain
        self.min_volume_fraction = min_volume_fraction
        self.validation_fraction = validation_fraction
        self.validation_criterion = validation_criterion
        self.objective = objective
        self.leaf_density_floor = leaf_density_floor
        self.split_gain_mode = split_gain_mode
        self.early_stopping_rounds = early_stopping_rounds
        self.col_subsample_per_tree = col_subsample_per_tree
        self.col_subsample_per_node = col_subsample_per_node
        self.row_subsampling_per_tree = row_subsampling_per_tree
        self.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement
        self.max_candidate_split_points = max_candidate_split_points
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.x_split_backend = x_split_backend
        self.x_max_bins = x_max_bins
        self.n_members = n_members
        self.n_exhaustive_members = n_exhaustive_members
        self.member_pair_budget = member_pair_budget
        self.dtype_overrides = dtype_overrides

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def __sklearn_clone__(self):
        """Clone while sharing immutable PyO3 ``Domain`` values."""
        parameters = self.get_params(deep=False)
        if isinstance(self.dtype_overrides, Mapping):
            parameters["dtype_overrides"] = dict(self.dtype_overrides)
        return self.__class__(**parameters)

    def _build_backend(
        self, *, n_samples=None, explicit_validation=False
    ) -> PyFlowPartitionTree:
        """Construct the Rust ``PyFlowPartitionTree`` backend."""
        return _call_with_pyo3_panic_translation(
            PyFlowPartitionTree,
            n_rounds=self.n_rounds,
            learning_rate=self.learning_rate,
            leaf_smoothing_lambda=self.leaf_smoothing_lambda,
            base_cdf=self.base_cdf,
            base_cdf_knots=self.base_cdf_knots,
            boundaries_expansion_factor=self.boundaries_expansion_factor,
            max_depth=int(1e6) if self.max_depth is None else self.max_depth,
            max_leaves=self.max_leaves,
            split_selection=self.split_selection,
            max_x_splits=self.max_x_splits,
            max_y_splits=self.max_y_splits,
            n_jobs=self.n_jobs,
            min_samples_xy=resolve_sample_size(self.min_samples_xy, n_samples, "min_samples_xy"),
            min_samples_x=resolve_sample_size(self.min_samples_x, n_samples, "min_samples_x"),
            min_samples_y=resolve_sample_size(self.min_samples_y, n_samples, "min_samples_y"),
            min_gain=self.min_gain,
            min_volume_fraction=self.min_volume_fraction,
            validation_fraction=0.0 if explicit_validation else resolve_sample_size(
                self.validation_fraction, n_samples, "validation_fraction", fraction=True
            ),
            validation_criterion=self.validation_criterion,
            early_stopping_rounds=self.early_stopping_rounds,
            col_subsample_per_tree=self.col_subsample_per_tree,
            col_subsample_per_node=self.col_subsample_per_node,
            row_subsampling_per_tree=resolve_sample_size(
                self.row_subsampling_per_tree, n_samples, "row_subsampling_per_tree", fraction=True
            ),
            row_subsampling_per_tree_with_replacement=self.row_subsampling_per_tree_with_replacement,
            max_candidate_split_points=self.max_candidate_split_points,
            min_samples_split=resolve_sample_size(
                self.min_samples_split, n_samples, "min_samples_split"
            ),
            seed=self.random_state,
            x_split_backend=self.x_split_backend,
            x_max_bins=self.x_max_bins,
            n_members=self.n_members,
            n_exhaustive_members=self.n_exhaustive_members,
            member_pair_budget=self.member_pair_budget,
            objective=self.objective,
            leaf_density_floor=self.leaf_density_floor,
            split_gain_mode=self.split_gain_mode,
        )

    def fit_with_validation(self, X, y, X_val, y_val):
        """Fit using the supplied validation data."""
        if X_val is None or y_val is None:
            raise ValueError("X_val and y_val must both be provided")
        return self.fit(X, y, X_val=X_val, y_val=y_val)

    def fit(self, X, y, *, X_val=None, y_val=None):
        """Fit a flow partition-tree regressor.

        Parameters
        ----------
        X : array-like or DataFrame
            Training features.
        y : array-like, Series or PTFrame
            One continuous outcome observed as points, intervals or grid readings.
        X_val, y_val : array-like or DataFrame, optional
            Explicit validation features and scalar targets.
        """
        _validate_outcome_frames(self, y, y_val=y_val)
        previous_state = self.__dict__.copy()
        try:
            return self._fit_transactionally(X, y, X_val, y_val)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(previous_state)
            raise

    def _fit_transactionally(self, X, y, X_val, y_val):
        """Build and commit a complete fitted wrapper state."""
        X, y = validate_data(
            self, X, y, accept_sparse=False, multi_output=False, skip_check_array=True
        )

        _validate_flow_dtype_overrides(self.dtype_overrides)
        _validate_flow_dtype_override_name_collisions(
            self.dtype_overrides, X, y
        )
        (
            features,
            targets,
            y_columns,
            categorical_metadata,
        ) = _prepare_regression_training_data(X, y, self.dtype_overrides)

        validation = {}
        if X_val is not None or y_val is not None:
            vx, vy = _prepare_regression_validation_data(
                X_val, y_val, targets, categorical_metadata
            )
            validation = {"X_val": vx, "y_val": vy}
        backend = self._build_backend(
            n_samples=features.height,
            explicit_validation=bool(validation),
        )
        _call_with_pyo3_panic_translation(backend.fit, features, targets, **validation)
        self._y_columns = y_columns
        self._public_target_names = dict(zip(
            targets.columns, _target_override_names(y, y_columns), strict=True
        ))
        self._categorical_metadata = categorical_metadata
        self._set_native_backend(backend)
        return self

    def _features(self, X):
        """Prepare features for Flow prediction."""
        return _prepare_regression_features(
            X, categorical_metadata=getattr(self, "_categorical_metadata", None)
        )

    def predict(self, X):
        """Predict conditional mean for each sample in ``X``."""
        check_is_fitted(self)
        X = validate_data(
            self, X, accept_sparse=False, reset=False, skip_check_array=True
        )
        features = self._features(X)
        preds = _call_with_pyo3_panic_translation(self.partition_tree_.predict, features)
        return preds.to_arrow().column(0).to_numpy()

    def predict_quantiles(self, X, alphas):
        """Predict per-row quantiles at the given ``alphas``.

        Returns
        -------
        ndarray of shape (n_samples, len(alphas))
        """
        check_is_fitted(self)
        X = validate_data(
            self, X, accept_sparse=False, reset=False, skip_check_array=True
        )
        features = self._features(X)
        q = _call_with_pyo3_panic_translation(
            self.partition_tree_.predict_quantiles, features, list(alphas)
        )
        return np.asarray(q, dtype=np.float64)

    def predict_cdf(self, X, y):
        """Predict ``P(Y <= y_i | X_i)`` for each row/value pair."""
        return self._predict_paired(X, y, "predict_cdf")

    def _predict_paired(self, X, values, backend_method_name):
        """Evaluate one scalar outcome per query row."""
        check_is_fitted(self)
        X = validate_data(
            self, X, accept_sparse=False, reset=False, skip_check_array=True
        )
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != len(X):
            raise ValueError(
                f"{backend_method_name} requires one value per query row; "
                f"got {len(X)} rows and shape {values.shape}"
            )
        features = self._features(X)
        method = getattr(self.partition_tree_, backend_method_name)
        return np.asarray(
            _call_with_pyo3_panic_translation(method, features, values.tolist()),
            dtype=np.float64,
        )

    def predict_log_prob(self, X, y):
        """Return the paired log probability mass or density."""
        return self._predict_paired(X, y, "predict_log_prob")

    def predict_pdf(self, X, y):
        """Return the paired conditional density."""
        return self._predict_paired(X, y, "predict_pdf")

    def predict_pmf(self, X, y):
        """Return the paired conditional probability mass."""
        return self._predict_paired(X, y, "predict_pmf")

    def predict_proba(self, X):
        """Return one fitted conditional distribution per row.

        Returns
        -------
        list
            Distributions with public target labels and piecewise-constant densities
            for continuous targets or sparse lattice masses for quantized targets.
        """
        check_is_fitted(self)
        X = validate_data(
            self, X, accept_sparse=False, reset=False, skip_check_array=True
        )
        features = self._features(X)
        laws = _call_with_pyo3_panic_translation(
            self.partition_tree_.predict_proba, features
        )
        return [PiecewiseDistribution(law, self._public_target_names) for law in laws]
