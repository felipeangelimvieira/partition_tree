//! A conditional density tree on the joint feature and outcome space.
//!
//! ```rust
//! use partition_tree::PartitionTree;
//! use partition_tree::PTFrame;
//! use arrow_array::record_batch;
//!
//! let x = PTFrame::from_batch(record_batch!(("x", Float64, [0., 1., 2., 3.])).unwrap()).unwrap();
//! let y = PTFrame::from_batch(record_batch!(("y", Float64, [0., 0.5, 1., 1.5])).unwrap()).unwrap();
//! let model = PartitionTree::with_defaults().fit(&x, &y, None).unwrap();
//! let density = model.predict_density(&x, &y).unwrap();
//! assert_eq!(density.len(), x.height());
//! ```
//!
//! ## Prediction API
//!
//! | Method                    | Returns                                      |
//! |---------------------------|----------------------------------------------|
//! | `predict`                 | `DataFrame` (point predictions per target)   |
//! | `predict_proba`           | `Vec<PiecewiseConstantDistribution>`          |
//! | `predict_mean_vectors`    | `Vec<MeanVector>`                             |
//! | `feature_importances`     | `HashMap<String, f64>`                        |
//! | `apply_x`                 | `Vec<Vec<usize>>` (leaves reachable by x)     |
//! | `apply_xy`                | `Vec<Vec<usize>>` (leaf for the (x, y) pair)  |
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::PTFrame;
use crate::api::{EstimatorCapabilities, FitError, OutcomeForm, PredictError};
use serde::{Deserialize, Serialize};

use crate::artifact::{ArtifactOptions, LoadError, LoadOptions, ModelPersistence, SaveError};
use crate::binning::{default_max_bins, validate_max_bins};
use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::partition_state::{
    PartitionResearchDiagnostics, PartitionTreeFittedState, PartitionTreePredictor,
    ResearchDiagnosticsError, validate_dtype_overrides_against_schema,
};
use crate::estimators::target_join::{join_targets, validate_target_dtypes};
use crate::loss::{LossFunc, SplitObjective};
use crate::predict::PredictionSchema;
use crate::predict::piecewise_distribution::{MeanVector, PiecewiseConstantDistribution};
use crate::split_result::SplitRestrictions;
use crate::tree::SplitRecord;
use crate::tree_builder::{TreeBuilder, TreeBuilderConfig};
use crate::x_split::{XHistogramConfig, XSplitBackend};

/// User-selected configuration required to fit or refit a partition tree.
#[derive(Serialize, Deserialize)]
pub struct PartitionTreeParams {
    /// Maximum number of leaves (`max_iter + 1` equivalent).
    pub max_leaves: usize,
    /// Maximum committed feature splits per tree.
    pub max_x_splits: Option<usize>,
    /// Maximum committed target splits per tree.
    pub max_y_splits: Option<usize>,
    pub n_jobs: crate::parallelism::WorkerBudget,
    /// Expansion factor applied to target column boundaries.
    pub boundaries_expansion_factor: f64,
    /// Minimum w_xy in each child.
    pub min_samples_xy: f64,
    /// Pseudo-count for shrinking leaf density ratios toward one.
    pub leaf_smoothing_lambda: f64,
    /// Minimum w_x in each child.
    pub min_samples_x: f64,
    /// Minimum w_y in each child.
    pub min_samples_y: f64,
    /// Minimum information gain for a split.
    pub min_gain: f64,
    /// Minimum target volume fraction `[0.0, 1.0]` each child must hold
    /// relative to its parent's target volume.
    pub min_volume_fraction: f64,
    /// Maximum tree depth.
    pub max_depth: usize,
    /// Minimum total samples in a parent to attempt a split.
    pub min_samples_split: f64,
    /// Fraction of rows to bootstrap-sample.
    /// `None` means use all rows.
    pub row_subsampling_per_tree: Option<f64>,
    /// Whether bootstrap sampling is done with replacement (`true`, default)
    /// or without replacement (`false`).
    pub row_subsampling_per_tree_with_replacement: bool,
    /// Fraction of feature columns to consider at each split.
    /// `None` means use all features.
    pub col_subsample_per_node: Option<f64>,
    /// Maximum number of candidate split points evaluated per column during a
    /// split search. `None` means consider every valid candidate.
    pub max_candidate_split_points: Option<usize>,
    /// Numeric X splits scan histogram bin boundaries by default.
    /// `Exact` scans every distinct value.
    pub x_split_backend: XSplitBackend,
    /// Bin budget per numeric feature. Used only when `x_split_backend` is
    /// [`XSplitBackend::Histogram`].
    pub x_max_bins: usize,
    /// Policy for choosing among admitted splits at a leaf.
    pub split_selection: crate::SplitSelection,
    /// Target measure used to order categorical splits and evaluate the objective.
    pub reference_measure: crate::ReferenceMeasure,
    pub loss: Option<Box<dyn LossFunc>>,
    /// RNG seed for reproducible bootstrap / feature subsampling.
    pub seed: Option<u64>,
    /// Per-column logical dtype overrides applied during fit and prediction.
    pub dtype_overrides: HashMap<String, LogicalDType>,
}

impl Clone for PartitionTreeParams {
    fn clone(&self) -> Self {
        Self {
            max_leaves: self.max_leaves,
            max_x_splits: self.max_x_splits,
            max_y_splits: self.max_y_splits,
            n_jobs: self.n_jobs.clone(),
            boundaries_expansion_factor: self.boundaries_expansion_factor,
            min_samples_xy: self.min_samples_xy,
            leaf_smoothing_lambda: self.leaf_smoothing_lambda,
            min_samples_x: self.min_samples_x,
            min_samples_y: self.min_samples_y,
            min_gain: self.min_gain,
            min_volume_fraction: self.min_volume_fraction,
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points: self.max_candidate_split_points,
            x_split_backend: self.x_split_backend,
            x_max_bins: self.x_max_bins,
            split_selection: self.split_selection,
            reference_measure: self.reference_measure,
            loss: self.loss.as_deref().map(LossFunc::clone_box),
            seed: self.seed,
            dtype_overrides: self.dtype_overrides.clone(),
        }
    }
}

impl fmt::Debug for PartitionTreeParams {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PartitionTreeParams")
            .field("max_leaves", &self.max_leaves)
            .field("max_x_splits", &self.max_x_splits)
            .field("max_y_splits", &self.max_y_splits)
            .field("n_jobs", &self.n_jobs)
            .field(
                "boundaries_expansion_factor",
                &self.boundaries_expansion_factor,
            )
            .field("leaf_smoothing_lambda", &self.leaf_smoothing_lambda)
            .field("min_samples_xy", &self.min_samples_xy)
            .field("min_samples_x", &self.min_samples_x)
            .field("min_samples_y", &self.min_samples_y)
            .field("min_gain", &self.min_gain)
            .field("min_volume_fraction", &self.min_volume_fraction)
            .field("max_depth", &self.max_depth)
            .field("min_samples_split", &self.min_samples_split)
            .field("row_subsampling_per_tree", &self.row_subsampling_per_tree)
            .field(
                "row_subsampling_per_tree_with_replacement",
                &self.row_subsampling_per_tree_with_replacement,
            )
            .field("col_subsample_per_node", &self.col_subsample_per_node)
            .field(
                "max_candidate_split_points",
                &self.max_candidate_split_points,
            )
            .field("x_split_backend", &self.x_split_backend)
            .field("x_max_bins", &self.x_max_bins)
            .field("split_selection", &self.split_selection)
            .field("reference_measure", &self.reference_measure)
            .field("loss", &self.loss.as_ref().map(|_| "configured"))
            .field("seed", &self.seed)
            .field("dtype_overrides", &self.dtype_overrides)
            .finish()
    }
}

impl PartialEq for PartitionTreeParams {
    fn eq(&self, other: &Self) -> bool {
        self.max_leaves == other.max_leaves
            && self.max_x_splits == other.max_x_splits
            && self.max_y_splits == other.max_y_splits
            && self.n_jobs == other.n_jobs
            && self.boundaries_expansion_factor == other.boundaries_expansion_factor
            && self.leaf_smoothing_lambda == other.leaf_smoothing_lambda
            && self.min_samples_xy == other.min_samples_xy
            && self.min_samples_x == other.min_samples_x
            && self.min_samples_y == other.min_samples_y
            && self.min_gain == other.min_gain
            && self.min_volume_fraction == other.min_volume_fraction
            && self.max_depth == other.max_depth
            && self.min_samples_split == other.min_samples_split
            && self.row_subsampling_per_tree == other.row_subsampling_per_tree
            && self.row_subsampling_per_tree_with_replacement
                == other.row_subsampling_per_tree_with_replacement
            && self.col_subsample_per_node == other.col_subsample_per_node
            && self.max_candidate_split_points == other.max_candidate_split_points
            && self.x_split_backend == other.x_split_backend
            && self.x_max_bins == other.x_max_bins
            && self.split_selection == other.split_selection
            && self.reference_measure == other.reference_measure
            && loss_params_equal(self.loss.as_deref(), other.loss.as_deref())
            && self.seed == other.seed
            && self.dtype_overrides == other.dtype_overrides
    }
}

pub(super) fn loss_params_equal(left: Option<&dyn LossFunc>, right: Option<&dyn LossFunc>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            let left = bincode::serialize(left);
            let right = bincode::serialize(right);
            matches!((left, right), (Ok(left), Ok(right)) if left == right)
        }
        _ => false,
    }
}

/// Estimator configuration plus optional compact fitted state.
#[derive(Clone)]
pub struct PartitionTree {
    params: PartitionTreeParams,
    fitted: Option<PartitionTreeFittedState>,
}

impl std::ops::Deref for PartitionTree {
    type Target = PartitionTreeParams;

    fn deref(&self) -> &Self::Target {
        &self.params
    }
}

impl std::ops::DerefMut for PartitionTree {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.params_mut()
    }
}

impl PartitionTree {
    /// Create a new estimator with full control over all parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_leaves: usize,
        boundaries_expansion_factor: f64,
        min_samples_xy: f64,
        min_samples_x: f64,
        min_samples_y: f64,
        min_gain: f64,
        min_volume_fraction: f64,
        max_depth: usize,
        min_samples_split: f64,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        loss: Option<(crate::ReferenceMeasure, Box<dyn LossFunc>)>,
        seed: Option<u64>,
        dtype_overrides: HashMap<String, LogicalDType>,
    ) -> Self {
        let (reference_measure, loss) = match loss {
            Some((reference, loss)) => (reference, Some(loss)),
            None => (crate::ReferenceMeasure::Geometric, None),
        };
        Self::from_params(PartitionTreeParams {
            max_leaves,
            max_x_splits: None,
            max_y_splits: None,
            n_jobs: Default::default(),
            boundaries_expansion_factor,
            min_samples_xy,
            min_samples_x,
            min_samples_y,
            min_gain,
            min_volume_fraction,
            max_depth,
            min_samples_split,
            row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement,
            col_subsample_per_node,
            max_candidate_split_points: None,
            x_split_backend: XSplitBackend::default(),
            x_max_bins: default_max_bins(),
            split_selection: Default::default(),
            leaf_smoothing_lambda: 0.0,
            reference_measure,
            loss,
            seed,
            dtype_overrides,
        })
    }

    /// Construct a tree with the default parameter values.
    pub fn with_defaults() -> Self {
        Self::from_params(PartitionTreeParams {
            max_leaves: usize::MAX,
            max_x_splits: None,
            max_y_splits: None,
            n_jobs: Default::default(),
            boundaries_expansion_factor: 0.1,
            min_samples_xy: 0.0,
            leaf_smoothing_lambda: 0.0,
            min_samples_x: 1.0,
            min_samples_y: 1.0,
            min_gain: 0.0,
            min_volume_fraction: 0.0,
            max_depth: usize::MAX,
            min_samples_split: 2.0,
            row_subsampling_per_tree: None,
            row_subsampling_per_tree_with_replacement: true,
            col_subsample_per_node: None,
            max_candidate_split_points: None,
            x_split_backend: XSplitBackend::default(),
            x_max_bins: default_max_bins(),
            split_selection: Default::default(),
            reference_measure: crate::ReferenceMeasure::Geometric,
            loss: None,
            seed: None,
            dtype_overrides: HashMap::new(),
        })
    }

    /// Creates an unfitted estimator from a complete parameter object.
    pub fn from_params(params: PartitionTreeParams) -> Self {
        Self {
            params,
            fitted: None,
        }
    }

    /// Checked construction boundary for decoded runtime state.
    pub fn try_from_parts(
        params: PartitionTreeParams,
        fitted: Option<PartitionTreeFittedState>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        crate::loss::validate_leaf_smoothing(params.leaf_smoothing_lambda).map_err(|reason| {
            LoadError::InvalidArtifact {
                path: "params.leaf_smoothing_lambda".into(),
                reason,
            }
        })?;
        if let Some(state) = &fitted {
            validate_dtype_overrides_against_schema(
                &params.dtype_overrides,
                state.predictor().schema(),
            )?;
        }
        let fitted = fitted
            .map(|mut state| {
                state.validate(options)?;
                state.smooth_leaves(params.leaf_smoothing_lambda, params.reference_measure);
                Ok::<_, LoadError>(state)
            })
            .transpose()?;
        Ok(Self { params, fitted })
    }

    pub fn params(&self) -> &PartitionTreeParams {
        &self.params
    }

    /// Choose the split policy for the next fit. Existing predictions use the fitted tree.
    pub fn set_split_selection(&mut self, policy: crate::SplitSelection) {
        self.params.split_selection = policy;
    }

    pub fn params_mut(&mut self) -> &mut PartitionTreeParams {
        self.fitted.take();
        &mut self.params
    }

    pub fn fitted_state(&self) -> Option<&PartitionTreeFittedState> {
        self.fitted.as_ref()
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Encodes this estimator as the canonical Partition Tree V0 artifact.
    pub fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        <Self as ModelPersistence>::to_bytes(self, options)
    }

    /// Loads a canonical Partition Tree artifact after bounded validation.
    pub fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError> {
        <Self as ModelPersistence>::from_bytes(bytes, options)
    }

    /// Saves exactly the bytes returned by [`Self::to_bytes`].
    pub fn save(&self, path: impl AsRef<Path>, options: ArtifactOptions) -> Result<(), SaveError> {
        let bytes = self.to_bytes(options)?;
        crate::artifact::model::write_artifact_file(path.as_ref(), &bytes)
    }

    /// Reads and loads a canonical artifact under the caller's byte limits.
    pub fn load(path: impl AsRef<Path>, options: LoadOptions) -> Result<Self, LoadError> {
        let bytes = crate::artifact::model::read_artifact_file(path.as_ref(), &options)?;
        Self::from_bytes(&bytes, options)
    }

    // ── Prediction helpers ─────────────────────────────────────────────

    /// Predict the conditional law from all leaves reachable across splits on `over`.
    pub fn predict_marginal(
        &self,
        x: &PTFrame,
        over: &[String],
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        self.with_query(x, Some(over), |predictor, dataset| {
            Ok(crate::ConditionalDistributions::new(
                predictor.shared_schema().clone(),
                predictor.shared_distributions(dataset)?,
                self.params.n_jobs.clone(),
            ))
        })
    }

    /// Evaluate one conditional density per paired feature and target row.
    pub fn predict_density(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            let predictor = self.fitted_predictor()?;
            let dataset = self.prediction_dataset(x, &[])?;
            crate::predict::conditional::paired_density(
                std::iter::once(predictor),
                &dataset,
                y,
                predictor.schema(),
            )
        })
    }

    /// Predict conditional distributions for every row of `x`.
    ///
    /// Returns a `Vec<PiecewiseConstantDistribution>` — one per row.
    /// The distributions can be queried for `mean_vector`, `pdf`,
    /// `pdf_segments`, `category_probabilities`, etc.
    pub fn predict_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        self.predict_proba_marginal(x, &[])
    }

    /// Return the target cells reached by the supplied features, combining both branches at omitted splits.
    pub fn predict_proba_marginal(
        &self,
        x: &PTFrame,
        over: &[String],
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            let predictor = self.fitted_predictor()?;
            let dataset = self.prediction_dataset(x, over)?;
            predictor.predict_distributions(&dataset)
        })
    }

    /// Predict mean vectors for every row of `x`.
    pub fn predict_mean_vectors(&self, x: &PTFrame) -> Result<Vec<MeanVector>, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_mean_vectors_in_pool(x)
        })
    }

    fn predict_mean_vectors_in_pool(&self, x: &PTFrame) -> Result<Vec<MeanVector>, PredictError> {
        let predictor = self.fitted_predictor()?;
        let dataset = self.prediction_dataset(x, &[])?;
        predictor.predict_mean_vectors(&dataset)
    }

    /// Feature importances (cumulative gain per column).
    ///
    /// If `normalize` is true, importances sum to 1.0.
    pub fn feature_importances(
        &self,
        normalize: bool,
    ) -> Result<HashMap<String, f64>, PredictError> {
        let state = self.fitted_state_or_error()?;
        Ok(state
            .diagnostics()
            .feature_importances(state.predictor().schema(), normalize))
    }

    /// Leaf indices reachable by each row's **features alone**, for any target
    /// value.
    ///
    /// A tree that splits on the target reaches one leaf per target-space
    /// region, so rows commonly map to several leaves — the same set backing
    /// [`predict_proba`](Self::predict_proba). Use [`apply_xy`](Self::apply_xy)
    /// when the targets are known and a single leaf per row is wanted.
    pub fn apply_x(&self, x: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.with_query(x, None, PartitionTreePredictor::apply_x)
    }

    /// Leaf indices for each row's **joint (x, y)** position.
    ///
    /// `y` uses the same column names as at fit time; they are prefixed with
    /// the configured target prefix here exactly as `fit` does. Every target
    /// column the tree constrains must be present, but null *values* are legal and route
    /// through the rules' `accept_none` flag.
    ///
    /// Rows map to a single leaf unless a *feature* column the tree splits on
    /// is missing from `x`.
    pub fn apply_xy(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.params
            .n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        let predictor = self.fitted_predictor()?;
        predictor
            .schema()
            .validate_feature_subset(&x.column_names().collect())?;
        let target_schema = predictor.target_schema();
        let required: Vec<String> = target_schema.iter().map(|(name, _)| name.clone()).collect();
        let xy = join_targets(x, y, &required)?;
        let dataset = predictor
            .schema()
            .query_dataset(&xy, &self.params.dtype_overrides)?;
        validate_target_dtypes(&dataset, &target_schema)?;
        predictor.apply_xy(&dataset)
    }

    /// Get detailed leaf information.
    pub fn leaves_info(&self) -> Result<Vec<crate::tree::LeafInfo>, PredictError> {
        self.fitted_predictor()?.leaf_info()
    }

    /// Target schema: `(column_name, logical_dtype)` pairs.
    pub fn target_schema(
        &self,
    ) -> Result<Vec<(String, crate::dataset_view::LogicalDType)>, PredictError> {
        Ok(self.fitted_predictor()?.target_schema())
    }

    /// Detailed nodes retained by a direct fit or research-profile artifact.
    pub fn research_diagnostics(
        &self,
    ) -> Result<&PartitionResearchDiagnostics, ResearchDiagnosticsError> {
        self.fitted
            .as_ref()
            .ok_or(ResearchDiagnosticsError::NotFitted)?
            .research_diagnostics()
    }

    /// Best-first split history when research diagnostics are available.
    pub fn get_split_history(&self) -> Result<&[SplitRecord], ResearchDiagnosticsError> {
        Ok(self.research_diagnostics()?.split_history())
    }

    // ── Internal helpers ───────────────────────────────────────────────

    fn fitted_state_or_error(&self) -> Result<&PartitionTreeFittedState, PredictError> {
        self.fitted.as_ref().ok_or(PredictError::NotFitted)
    }

    pub fn fitted_predictor(&self) -> Result<&PartitionTreePredictor, PredictError> {
        Ok(self.fitted_state_or_error()?.predictor())
    }

    fn prediction_dataset(
        &self,
        x: &PTFrame,
        over: &[String],
    ) -> Result<NativeDataset, PredictError> {
        self.fitted_predictor()?.schema().frame_query(x, Some(over))
    }

    fn fit_dataset(&self, dataset: &dyn DatasetView) -> Result<Self, FitError> {
        crate::loss::validate_leaf_smoothing(self.params.leaf_smoothing_lambda)
            .map_err(FitError::InvalidInput)?;
        crate::tree_builder::validate_sampling_fraction(
            "col_subsample_per_node",
            self.params.col_subsample_per_node,
        )?;
        validate_max_bins("x_max_bins", self.params.x_max_bins).map_err(FitError::InvalidInput)?;
        let prediction_schema =
            PredictionSchema::from_training(dataset, &self.params.dtype_overrides, &HashMap::new())
                .map_err(save_as_fit)?;

        let config = self.build_config();
        // Clone the loss non-destructively so `self.loss` is preserved for
        // future `fit` calls and so we can return it in the fitted struct.
        let loss: Box<dyn LossFunc> = self
            .params
            .loss
            .as_deref()
            .map(|l| l.clone_box())
            .unwrap_or_else(|| Box::new(SplitObjective::Nll));
        let registry = Arc::new(DTypeRegistry::default());

        let builder = TreeBuilder::new(config, loss.clone_box(), registry)?;
        let tree = builder.build(dataset);

        // ── 4. Convert and drop the fit-oriented builder tree ─────────
        let mut fitted = PartitionTreeFittedState::try_from_tree_with_shared_schema(
            &tree,
            Arc::new(prediction_schema),
        )
        .map_err(save_as_fit)?;
        drop(tree);

        fitted.smooth_leaves(
            self.params.leaf_smoothing_lambda,
            self.params.reference_measure,
        );
        Ok(PartitionTree {
            params: self.params.clone(),
            fitted: Some(fitted),
        })
    }

    /// Prepare a query in the fitted axes' domains before traversing the compact tree.
    fn with_query<T: Send>(
        &self,
        x: &PTFrame,
        over: Option<&[String]>,
        query: impl FnOnce(&PartitionTreePredictor, &dyn DatasetView) -> Result<T, PredictError> + Send,
    ) -> Result<T, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            let predictor = self.fitted_predictor()?;
            let dataset = predictor.schema().frame_query(x, over)?;
            query(predictor, &dataset)
        })
    }

    fn build_config(&self) -> TreeBuilderConfig {
        TreeBuilderConfig {
            split_selection: self.params.split_selection,
            reference: self.params.reference_measure,
            max_leaves: self.params.max_leaves,
            max_x_splits: self.params.max_x_splits,
            max_y_splits: self.params.max_y_splits,
            boundaries_expansion_factor: self.params.boundaries_expansion_factor,
            restrictions: SplitRestrictions {
                min_samples_xy: self.params.min_samples_xy,
                min_samples_x: self.params.min_samples_x,
                min_samples_y: self.params.min_samples_y,
                min_gain: self.params.min_gain,
                min_volume_fraction: self.params.min_volume_fraction,
                max_depth: self.params.max_depth,
                min_samples_split: self.params.min_samples_split,
            },
            row_subsampling_per_tree: self.params.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .params
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_tree: None,
            col_subsample_per_node: self.params.col_subsample_per_node,
            max_candidate_split_points: self.params.max_candidate_split_points,
            seed: self.params.seed,
            x_split_backend: self.params.x_split_backend,
            x_histogram: XHistogramConfig {
                max_bins: self.params.x_max_bins,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Fitting and prediction
// ---------------------------------------------------------------------------

impl crate::PredictDistribution for PartitionTree {
    fn predict_distribution(
        &self,
        x: &PTFrame,
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        self.predict_marginal(x, &[])
    }
}

impl EstimatorCapabilities for PartitionTree {
    const NAME: &'static str = "PartitionTree";
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm] =
        &[OutcomeForm::Point, OutcomeForm::QuantizedInterval];
}

impl PartitionTree {
    pub fn fit(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<Self, FitError> {
        Self::validate_outcomes(y)?;
        self.params.n_jobs.install(FitError::InvalidInput, || {
            let dataset = NativeDataset::training(x, y, weights, &self.params.dtype_overrides)
                .map_err(FitError::InvalidInput)?;
            self.fit_dataset(&dataset)
        })
    }

    pub fn predict(&self, x: &PTFrame) -> Result<PTFrame, PredictError> {
        self.with_query(x, Some(&[]), PartitionTreePredictor::predict_frame)
    }
}

fn save_as_fit(error: SaveError) -> FitError {
    FitError::InvalidInput(format!("failed to construct compact fitted state: {error}"))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    use super::*;
    use crate::DEFAULT_HISTOGRAM_MAX_BINS;
    use crate::conf::target_name;
    use crate::predict::{CompactNode, CompactRule};
    use arrow_array::{ArrayRef, Float64Array};

    fn make_xy() -> (PTFrame, PTFrame) {
        let x1: Vec<Option<f64>> = (0..100)
            .map(|i| Some(if i % 4 < 2 { 1.0 } else { 2.0 }))
            .collect();
        let x2: Vec<Option<f64>> = (0..100)
            .map(|i| Some(if i % 3 == 0 { 1.0 } else { 2.0 }))
            .collect();
        let y: Vec<Option<f64>> = (0..100)
            .map(|i| Some(if i % 4 < 2 { 2.0 } else { 4.0 }))
            .collect();

        let x = PTFrame::from_columns([
            ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
            ("x2", Arc::new(Float64Array::from(x2)) as ArrayRef),
        ])
        .unwrap();

        let y_df =
            PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap();

        (x, y_df)
    }

    fn root_rule<'a>(model: &'a PartitionTree, name: &str) -> &'a CompactRule {
        let predictor = model.fitted_state().unwrap().predictor();
        let axis = predictor.schema().axis_id(name).unwrap();
        predictor
            .root_rules()
            .iter()
            .find_map(|(candidate, rule)| (*candidate == axis).then_some(rule))
            .unwrap()
    }

    #[test]
    fn fit_and_predict_roundtrip() {
        let (x, y) = make_xy();
        let x = x.rename("x1", "targeting_score").unwrap();
        let y = y.rename("y", "target_score").unwrap();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).expect("fit should succeed");
        let preds = fitted.predict(&x).expect("predict should succeed");

        assert_eq!(preds.height(), x.height());
        assert!(
            preds.batch().column_by_name("target_score").is_some(),
            "prediction should preserve the target label"
        );
        assert_eq!(fitted.target_schema().unwrap().len(), 1);
        assert!(
            fitted
                .predict_density(&x, &y)
                .unwrap()
                .iter()
                .all(|value| *value > 0.0)
        );
        assert!(
            fitted
                .apply_xy(&x, &y)
                .unwrap()
                .iter()
                .all(|leaves| leaves.len() == 1)
        );
    }

    #[test]
    fn fit_reports_reserved_feature_names() {
        let (x, y) = make_xy();
        let reserved = target_name("score");
        let x = x.rename("x1", &reserved).unwrap();
        let mut model = PartitionTree::with_defaults();
        let error = model
            .fit(&x, &y, None)
            .err()
            .expect("reserved feature name must fail");
        assert!(matches!(error, FitError::InvalidInput(_)));
        assert!(error.to_string().contains(&reserved));
    }

    #[test]
    fn predict_proba_returns_distributions() {
        let (x, y) = make_xy();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).unwrap();
        let dists = fitted
            .predict_proba(&x)
            .expect("predict_proba should succeed");

        assert_eq!(dists.len(), x.height());
        // At least some distributions should have positive mass
        let has_positive = dists.iter().any(|d| d.total_mass() > 0.0);
        assert!(
            has_positive,
            "at least one distribution should have positive mass"
        );
    }

    #[test]
    fn feature_importances_are_nonempty() {
        // Data where x1 < 5.0 correlates with low y, x1 >= 5.0 with high y,
        // producing children with different densities and positive gain.
        let x1: Vec<Option<f64>> = (0..100).map(|i| Some(i as f64 / 10.0)).collect();
        let y_vals: Vec<Option<f64>> = (0..100)
            .map(|i| Some(if i < 50 { 1.0 } else { 9.0 }))
            .collect();

        let x =
            PTFrame::from_columns([("x1", Arc::new(Float64Array::from(x1)) as ArrayRef)]).unwrap();
        let y = PTFrame::from_columns([("y", Arc::new(Float64Array::from(y_vals)) as ArrayRef)])
            .unwrap();

        let mut model = PartitionTree::with_defaults();
        let fitted = model.fit(&x, &y, None).unwrap();
        let imp = fitted.feature_importances(true).unwrap();

        // There should be at least one feature with positive importance
        assert!(!imp.is_empty());
        let total: f64 = imp.values().sum();
        assert!(
            (total - 1.0).abs() < 1e-10,
            "normalized importances should sum to 1.0"
        );
    }

    #[test]
    fn apply_x_returns_leaf_indices() {
        let (x, y) = make_xy();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).unwrap();
        let leaf_indices = fitted.apply_x(&x).unwrap();

        assert_eq!(leaf_indices.len(), x.height());
        let tree = fitted.fitted_state().unwrap().predictor().tree();
        for row_leaves in leaf_indices {
            for idx in row_leaves {
                assert!(
                    matches!(tree.nodes()[idx], CompactNode::Leaf { .. }),
                    "apply_x should return leaf node indices"
                );
            }
        }
    }

    #[test]
    fn leaves_info_matches_tree() {
        let (x, y) = make_xy();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).unwrap();
        let infos = fitted.leaves_info().unwrap();

        let tree = fitted.fitted_state().unwrap().predictor().tree();
        assert_eq!(infos.len(), tree.leaf_payloads().len());
    }

    #[test]
    fn not_fitted_returns_error() {
        let model = PartitionTree::with_defaults();
        let x =
            PTFrame::from_columns([("x1", Arc::new(Float64Array::from(vec![1.0f64])) as ArrayRef)])
                .unwrap();

        assert!(matches!(model.predict(&x), Err(PredictError::NotFitted)));
        assert!(matches!(
            model.predict_proba(&x),
            Err(PredictError::NotFitted)
        ));
        assert!(matches!(
            model.feature_importances(true),
            Err(PredictError::NotFitted)
        ));
        assert!(matches!(model.apply_x(&x), Err(PredictError::NotFitted)));
    }

    #[test]
    fn predictions_match_actual_values() {
        // y = 2*x1, so for x1=1 → y=2, x1=2 → y=4
        let (x, y) = make_xy();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).unwrap();
        let preds = fitted.predict(&x).unwrap();

        let pred_col = preds
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let y_col = y
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        // Predictions should be in a plausible range (midpoint of leaf interval)
        for i in 0..x.height() {
            let p = pred_col.value(i);
            let a = y_col.value(i);
            assert!(
                (p - a).abs() <= 2.0,
                "row {i}: predicted {p} vs actual {a} differs by more than 2.0"
            );
        }
    }

    #[test]
    fn fitted_clone_preserves_params_structure_and_predictions() {
        let (x, y) = make_xy();
        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            HashMap::new(),
        );
        let fitted = model.fit(&x, &y, None).unwrap();

        let restored = fitted.clone();

        // ── Config fields should match ──
        assert_eq!(restored.params().max_leaves, fitted.params().max_leaves);
        assert_eq!(restored.params().max_depth, fitted.params().max_depth);
        assert!((restored.params().min_gain - fitted.params().min_gain).abs() < 1e-15);

        // ── Tree structure should match ──
        let t1 = fitted.fitted_state().unwrap().predictor().tree();
        let t2 = restored.fitted_state().unwrap().predictor().tree();
        assert_eq!(t1.leaf_payloads().len(), t2.leaf_payloads().len());
        assert_eq!(t1.nodes().len(), t2.nodes().len());
        assert_eq!(
            fitted.get_split_history().unwrap().len(),
            restored.get_split_history().unwrap().len()
        );

        // ── Predictions should be identical ──
        let preds_orig = fitted.predict(&x).unwrap();
        let preds_rest = restored.predict(&x).unwrap();
        let col_orig = preds_orig
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let col_rest = preds_rest
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        for i in 0..x.height() {
            let a = col_orig.value(i);
            let b = col_rest.value(i);
            assert!(
                (a - b).abs() < 1e-12,
                "row {i}: original {a} vs cloned {b} differ"
            );
        }
    }

    #[test]
    fn fit_uses_dtype_overrides_for_named_columns() {
        let x = PTFrame::from_columns([(
            "x1",
            Arc::new(Float64Array::from(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])) as ArrayRef,
        )])
        .unwrap();
        let y = PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(vec![
                10.0_f64, 10.0, 20.0, 20.0, 30.0, 30.0,
            ])) as ArrayRef,
        )])
        .unwrap();

        let mut dtype_overrides = HashMap::new();
        dtype_overrides.insert("x1".to_string(), LogicalDType::Integer);

        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            dtype_overrides,
        );

        let fitted = model.fit(&x, &y, None).expect("fit should succeed");
        let root_rule = root_rule(&fitted, "x1");

        assert!(
            matches!(root_rule, CompactRule::Integer { .. }),
            "expected x1 to use IntegerInterval after override"
        );
        assert!(
            !matches!(root_rule, CompactRule::Continuous { .. }),
            "override should replace the default continuous rule"
        );

        let preds = fitted.predict(&x).expect("predict should succeed");
        assert_eq!(preds.height(), x.height());
    }

    #[test]
    fn fit_uses_quantized_continuous_override_for_named_columns() {
        let x = PTFrame::from_columns([(
            "x1",
            Arc::new(Float64Array::from(vec![0.0_f64, 0.5, 1.0, 1.5, 2.0, 2.5])) as ArrayRef,
        )])
        .unwrap();
        let y = PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(vec![
                10.0_f64, 10.0, 20.0, 20.0, 30.0, 30.0,
            ])) as ArrayRef,
        )])
        .unwrap();

        let mut dtype_overrides = HashMap::new();
        dtype_overrides.insert(
            "x1".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );

        let mut model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            dtype_overrides,
        );

        let fitted = model.fit(&x, &y, None).expect("fit should succeed");
        let root_rule = root_rule(&fitted, "x1");

        assert!(
            matches!(root_rule, CompactRule::QuantizedContinuous { .. }),
            "expected x1 to use QuantizedContinuousInterval after override"
        );

        let preds = fitted.predict(&x).expect("predict should succeed");
        assert_eq!(preds.height(), x.height());
    }

    #[test]
    fn quantized_continuous_resolution_one_matches_integer_override() {
        let x = PTFrame::from_columns([(
            "x1",
            Arc::new(Float64Array::from(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])) as ArrayRef,
        )])
        .unwrap();
        let y = PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(vec![
                10.0_f64, 10.0, 20.0, 20.0, 30.0, 30.0,
            ])) as ArrayRef,
        )])
        .unwrap();

        let mut integer_overrides = HashMap::new();
        integer_overrides.insert("x1".to_string(), LogicalDType::Integer);

        let mut quantized_overrides = HashMap::new();
        quantized_overrides.insert(
            "x1".to_string(),
            LogicalDType::quantized_continuous(1.0).unwrap(),
        );

        let mut integer_model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            integer_overrides,
        );
        let mut quantized_model = PartitionTree::new(
            13,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            6,
            2.0,
            None,
            true,
            None,
            None,
            None,
            quantized_overrides,
        );

        let fitted_integer = integer_model
            .fit(&x, &y, None)
            .expect("integer fit should succeed");
        let fitted_quantized = quantized_model
            .fit(&x, &y, None)
            .expect("quantized fit should succeed");

        let integer_rule = root_rule(&fitted_integer, "x1");
        let quantized_rule = root_rule(&fitted_quantized, "x1");

        assert!(matches!(integer_rule, CompactRule::Integer { .. }));
        assert!(matches!(
            quantized_rule,
            CompactRule::QuantizedContinuous { .. }
        ));

        let preds_integer = fitted_integer
            .predict(&x)
            .expect("integer predict should succeed");
        let preds_quantized = fitted_quantized
            .predict(&x)
            .expect("quantized predict should succeed");
        let integer_col = preds_integer
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let quantized_col = preds_quantized
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        for row in 0..x.height() {
            let a = integer_col.value(row);
            let b = quantized_col.value(row);
            assert!(
                (a - b).abs() < 1e-12,
                "row {row}: integer prediction {a} differs from quantized prediction {b}"
            );
        }

        assert_eq!(
            fitted_integer.apply_x(&x).unwrap(),
            fitted_quantized.apply_x(&x).unwrap()
        );
    }

    #[test]
    fn quantized_target_zero_expansion_preserves_large_negative_odd_domain() {
        let low_value = -9_000_000_000_000_129_i64;
        let high_value = -9_000_000_000_000_001_i64;
        let x = PTFrame::from_columns([(
            "x1",
            Arc::new(Float64Array::from(
                (0..16).map(|i| i as f64).collect::<Vec<_>>(),
            )) as ArrayRef,
        )])
        .unwrap();
        let y = PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(
                (0..16)
                    .map(|i| {
                        if i % 2 == 0 {
                            low_value as f64
                        } else {
                            high_value as f64
                        }
                    })
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        )])
        .unwrap();
        let mut model = PartitionTree::with_defaults();
        model.params_mut().max_leaves = 1;
        model.params_mut().boundaries_expansion_factor = 0.0;
        model.params_mut().dtype_overrides.insert(
            target_name("y"),
            LogicalDType::quantized_continuous(1.0).unwrap(),
        );

        let fitted = model.fit(&x, &y, None).unwrap();
        let interval = root_rule(&fitted, target_name("y").as_str());
        let CompactRule::QuantizedContinuous {
            low_index,
            high_index,
            domain_low_index,
            domain_high_index,
            ..
        } = interval
        else {
            panic!("target root rule must retain quantized geometry")
        };

        assert_eq!((*low_index, *high_index), (low_value, high_value));
        assert_eq!(
            (*domain_low_index, *domain_high_index),
            (low_value, high_value)
        );
    }
    // ── Histogram X split backend ──────────────────────────────────────

    fn make_step_xy(n: usize, step_at: f64) -> (PTFrame, PTFrame) {
        let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x1
            .iter()
            .map(|&v| if v < step_at { 2.0 } else { 4.0 })
            .collect();
        (
            PTFrame::from_columns([("x1", Arc::new(Float64Array::from(x1)) as ArrayRef)]).unwrap(),
            PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap(),
        )
    }

    fn first_x_gain(model: &PartitionTree) -> f64 {
        model
            .get_split_history()
            .expect("model must retain direct-fit diagnostics")
            .iter()
            .find(|s| s.col_name == "x1")
            .map(|s| s.gain)
            .expect("the step data must produce an x1 split")
    }

    #[test]
    fn x_split_backend_defaults_to_histogram_and_survives_an_unfitted_clone() {
        let model = PartitionTree::with_defaults();
        assert_eq!(model.params().x_split_backend, XSplitBackend::Histogram);
        assert_eq!(model.params().x_max_bins, DEFAULT_HISTOGRAM_MAX_BINS);

        let cloned = model.clone();
        assert_eq!(cloned.params().x_split_backend, XSplitBackend::Histogram);
        assert_eq!(cloned.params().x_max_bins, DEFAULT_HISTOGRAM_MAX_BINS);
    }

    #[test]
    fn x_max_bins_below_two_is_rejected_at_fit() {
        let (x, y) = make_step_xy(16, 5.0);
        let mut model = PartitionTree::with_defaults();
        model.params_mut().x_split_backend = XSplitBackend::Histogram;
        model.params_mut().x_max_bins = 1;

        match model.fit(&x, &y, None) {
            Err(FitError::InvalidInput(msg)) => assert!(
                msg.contains("x_max_bins"),
                "unexpected error message: {msg}"
            ),
            Err(other) => panic!("unexpected error: {other:?}"),
            Ok(_) => panic!("fit must reject 1 bin"),
        }
    }

    #[test]
    fn histogram_backend_reaches_the_tree_builder() {
        let (x, y) = make_step_xy(64, 10.0);

        let mut exact = PartitionTree::with_defaults();
        exact.params_mut().x_split_backend = XSplitBackend::Exact;
        exact.params_mut().max_leaves = 4;
        let exact = exact.fit(&x, &y, None).expect("exact fit should succeed");

        let mut coarse = PartitionTree::with_defaults();
        coarse.params_mut().max_leaves = 4;
        coarse.params_mut().x_split_backend = XSplitBackend::Histogram;
        coarse.params_mut().x_max_bins = 2;
        let coarse = coarse
            .fit(&x, &y, None)
            .expect("histogram fit should succeed");

        assert!(
            first_x_gain(&coarse) < first_x_gain(&exact),
            "a two-bin histogram cannot reach the exact threshold: coarse {} vs exact {}",
            first_x_gain(&coarse),
            first_x_gain(&exact)
        );
    }
}
