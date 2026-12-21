//! An ensemble that averages the conditional distributions of its fitted members.
//!
//! ```rust
//! use std::sync::Arc;
//! use arrow_array::{ArrayRef, Float64Array};
//! use partition_tree::PTFrame;
//! use partition_tree::PartitionForest;
//!
//! let x = PTFrame::from_columns([("age", Arc::new(Float64Array::from(vec![2., 4., 6.])) as ArrayRef)]).unwrap();
//! let y = PTFrame::from_columns([("outcome", Arc::new(Float64Array::from(vec![0., 1., 3.])) as ArrayRef)]).unwrap();
//! let model = PartitionForest::default().fit(&x, &y, None).unwrap();
//! assert_eq!(model.predict(&x).unwrap().batch().num_rows(), 3);
//! ```
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::PTFrame;
use crate::api::{EstimatorCapabilities, FitError, OutcomeForm, PredictError};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::artifact::{ArtifactOptions, LoadError, LoadOptions, ModelPersistence, SaveError};
use crate::binning::{default_max_bins, validate_max_bins};
use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::partition_state::{
    PartitionForestFittedState, PartitionResearchDiagnostics, PartitionTreeFittedState,
    ResearchDiagnosticsError, validate_dtype_overrides_against_schema,
};
use crate::estimators::target_join::{join_targets, validate_target_dtypes};
use crate::estimators::tree::loss_params_equal;
use crate::loss::{LossFunc, SplitObjective};
use crate::predict::PredictionSchema;
use crate::predict::piecewise_distribution::{MeanVector, PiecewiseConstantDistribution};
use crate::split_result::SplitRestrictions;
use crate::tree::Tree;
use crate::tree_builder::{TreeBuilder, TreeBuilderConfig};
use crate::x_split::histogram::HistogramXSplitStrategy;
use crate::x_split::{XHistogramConfig, XSplitBackend};

// ---------------------------------------------------------------------------
// PartitionForest
// ---------------------------------------------------------------------------

/// One tree's `(density, low, high)` segments for a single sample, paired with
/// that tree's total predicted mass. The mass decides whether the tree
/// contributes to the mixture at all; it is not a weight, since the segments
/// are already normalised per tree.
type TreeSegmentsWithMass<'a> = (&'a [(f64, f64, f64)], f64);

#[cfg(test)]
#[derive(Default)]
struct BuilderTreeLifetimeProbe {
    created: std::sync::atomic::AtomicUsize,
    dropped: std::sync::atomic::AtomicUsize,
    live: std::sync::atomic::AtomicUsize,
    peak_live: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl BuilderTreeLifetimeProbe {
    fn begin(self: &Arc<Self>) -> BuilderTreeLifetimeToken {
        use std::sync::atomic::Ordering;

        self.created.fetch_add(1, Ordering::SeqCst);
        let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_live.fetch_max(live, Ordering::SeqCst);
        BuilderTreeLifetimeToken(Arc::clone(self))
    }
}

#[cfg(test)]
struct BuilderTreeLifetimeToken(Arc<BuilderTreeLifetimeProbe>);

#[cfg(test)]
impl Drop for BuilderTreeLifetimeToken {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;

        self.0.live.fetch_sub(1, Ordering::SeqCst);
        self.0.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

struct PendingBuilderTree {
    tree: Tree,
    #[cfg(test)]
    _lifetime: Option<BuilderTreeLifetimeToken>,
}

impl PendingBuilderTree {
    #[cfg(not(test))]
    fn new(tree: Tree) -> Self {
        Self { tree }
    }

    #[cfg(test)]
    fn new(tree: Tree, probe: Option<&Arc<BuilderTreeLifetimeProbe>>) -> Self {
        Self {
            tree,
            _lifetime: probe.map(BuilderTreeLifetimeProbe::begin),
        }
    }

    fn compact(self, schema: Arc<PredictionSchema>) -> Result<PartitionTreeFittedState, SaveError> {
        let compact =
            PartitionTreeFittedState::try_from_tree_with_shared_schema(&self.tree, schema);
        drop(self);
        compact
    }
}

/// Ensemble estimator that combines partition trees.
///
/// Trees are grown in parallel over a shared [`DatasetView`]. Each tree
/// receives its own deterministic seed derived from `base_seed + tree_index`.
///
/// # Prediction
///
/// | Method                | Returns                                       |
/// |-----------------------|-----------------------------------------------|
/// | `predict`             | `PTFrame` (ensemble-averaged point preds)   |
/// | `predict_proba`       | `Vec<PiecewiseConstantDistribution>`           |
/// | `predict_trees_proba` | `Vec<Vec<PiecewiseConstantDistribution>>`      |
/// | `predict_mean_vectors`| `Vec<MeanVector>`                              |
/// | `feature_importances` | `HashMap<String, f64>`                         |
/// | `apply_x`             | `Vec<Vec<Vec<usize>>>` (leaves reachable by x) |
/// | `apply_xy`            | `Vec<Vec<Vec<usize>>>` (leaf per (x, y) pair)  |
#[derive(Serialize, Deserialize)]
pub struct PartitionForestParams {
    // ── Forest-level parameters ───────────────────────────────────────
    /// Number of trees in the ensemble.
    pub n_estimators: usize,
    // ── Per-tree builder configuration ────────────────────────────────
    /// Maximum number of leaves per tree.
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
    // Loss
    /// Policy for choosing among admitted splits at a leaf.
    pub split_selection: crate::SplitSelection,
    /// Target measure used to order categorical splits and evaluate the objective.
    pub reference_measure: crate::ReferenceMeasure,
    pub loss: Option<Box<dyn LossFunc>>,

    /// Base random seed. Tree `i` receives `base_seed + i`.
    pub seed: Option<usize>,

    // ── Stochastic tree parameters ────────────────────────────────────
    /// Fraction of rows to bootstrap-sample per tree.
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
    /// Per-column logical dtype overrides applied during fit and prediction.
    pub dtype_overrides: HashMap<String, LogicalDType>,
}

impl Clone for PartitionForestParams {
    fn clone(&self) -> Self {
        Self {
            n_estimators: self.n_estimators,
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
            split_selection: self.split_selection,
            reference_measure: self.reference_measure,
            loss: self.loss.as_deref().map(LossFunc::clone_box),
            seed: self.seed,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points: self.max_candidate_split_points,
            x_split_backend: self.x_split_backend,
            x_max_bins: self.x_max_bins,
            dtype_overrides: self.dtype_overrides.clone(),
        }
    }
}

impl fmt::Debug for PartitionForestParams {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PartitionForestParams")
            .field("n_estimators", &self.n_estimators)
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
            .field("split_selection", &self.split_selection)
            .field("reference_measure", &self.reference_measure)
            .field("loss", &self.loss.as_ref().map(|_| "configured"))
            .field("seed", &self.seed)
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
            .field("dtype_overrides", &self.dtype_overrides)
            .finish()
    }
}

impl PartialEq for PartitionForestParams {
    fn eq(&self, other: &Self) -> bool {
        self.n_estimators == other.n_estimators
            && self.max_x_splits == other.max_x_splits
            && self.max_y_splits == other.max_y_splits
            && self.n_jobs == other.n_jobs
            && self.max_leaves == other.max_leaves
            && self.boundaries_expansion_factor == other.boundaries_expansion_factor
            && self.leaf_smoothing_lambda == other.leaf_smoothing_lambda
            && self.min_samples_xy == other.min_samples_xy
            && self.min_samples_x == other.min_samples_x
            && self.min_samples_y == other.min_samples_y
            && self.min_gain == other.min_gain
            && self.min_volume_fraction == other.min_volume_fraction
            && self.max_depth == other.max_depth
            && self.min_samples_split == other.min_samples_split
            && self.split_selection == other.split_selection
            && self.reference_measure == other.reference_measure
            && loss_params_equal(self.loss.as_deref(), other.loss.as_deref())
            && self.seed == other.seed
            && self.row_subsampling_per_tree == other.row_subsampling_per_tree
            && self.row_subsampling_per_tree_with_replacement
                == other.row_subsampling_per_tree_with_replacement
            && self.col_subsample_per_node == other.col_subsample_per_node
            && self.max_candidate_split_points == other.max_candidate_split_points
            && self.x_split_backend == other.x_split_backend
            && self.x_max_bins == other.x_max_bins
            && self.dtype_overrides == other.dtype_overrides
    }
}

#[derive(Clone)]
pub struct PartitionForest {
    params: PartitionForestParams,
    fitted: Option<PartitionForestFittedState>,
    #[cfg(test)]
    builder_lifetime_probe: Option<Arc<BuilderTreeLifetimeProbe>>,
}

impl std::ops::Deref for PartitionForest {
    type Target = PartitionForestParams;

    fn deref(&self) -> &Self::Target {
        &self.params
    }
}

impl std::ops::DerefMut for PartitionForest {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.params_mut()
    }
}

impl PartitionForest {
    const CONTINUOUS_MERGE_TOLERANCE: f64 = 1e-12;

    /// Create a new forest estimator with full control over parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_estimators: usize,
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
        seed: Option<usize>,
        dtype_overrides: HashMap<String, LogicalDType>,
    ) -> Self {
        let (reference_measure, loss) = match loss {
            Some((reference, loss)) => (reference, Some(loss)),
            None => (crate::ReferenceMeasure::Geometric, None),
        };
        Self::from_params(PartitionForestParams {
            n_estimators: n_estimators,
            max_leaves: max_leaves,
            max_x_splits: None,
            max_y_splits: None,
            n_jobs: Default::default(),
            boundaries_expansion_factor: boundaries_expansion_factor,
            min_samples_xy: min_samples_xy,
            min_samples_x: min_samples_x,
            min_samples_y: min_samples_y,
            min_gain: min_gain,
            min_volume_fraction: min_volume_fraction,
            max_depth: max_depth,
            min_samples_split: min_samples_split,
            row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement,
            col_subsample_per_node,
            max_candidate_split_points: None,
            x_split_backend: XSplitBackend::default(),
            x_max_bins: default_max_bins(),
            dtype_overrides,
            split_selection: Default::default(),
            leaf_smoothing_lambda: 0.0,
            reference_measure,
            loss,
            seed: seed,
        })
    }

    /// Sensible defaults for the forest.
    pub fn with_defaults() -> Self {
        Self::from_params(PartitionForestParams {
            n_estimators: 100,
            seed: Some(42),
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
            dtype_overrides: HashMap::new(),
            split_selection: Default::default(),
            reference_measure: crate::ReferenceMeasure::Geometric,
            loss: None,
        })
    }

    pub fn from_params(params: PartitionForestParams) -> Self {
        Self {
            params,
            fitted: None,
            #[cfg(test)]
            builder_lifetime_probe: None,
        }
    }

    pub fn try_from_parts(
        params: PartitionForestParams,
        fitted: Option<PartitionForestFittedState>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        crate::loss::validate_leaf_smoothing(params.leaf_smoothing_lambda).map_err(|reason| {
            LoadError::InvalidArtifact {
                path: "params.leaf_smoothing_lambda".into(),
                reason,
            }
        })?;
        if let Some(state) = &fitted {
            validate_dtype_overrides_against_schema(&params.dtype_overrides, state.schema())?;
        }
        let fitted = fitted
            .map(|mut state| {
                if state.members().len() != params.n_estimators {
                    return Err(LoadError::InvalidArtifact {
                        path: "forest.members".to_string(),
                        reason: format!(
                            "member count {} does not match n_estimators {}",
                            state.members().len(),
                            params.n_estimators
                        ),
                    });
                }
                state.validate(options)?;
                state.smooth_leaves(params.leaf_smoothing_lambda, params.reference_measure);
                Ok::<_, LoadError>(state)
            })
            .transpose()?;
        Ok(Self {
            params,
            fitted,
            #[cfg(test)]
            builder_lifetime_probe: None,
        })
    }

    pub fn params(&self) -> &PartitionForestParams {
        &self.params
    }

    /// Choose the split policy for the next fit. Existing predictions use the fitted tree.
    pub fn set_split_selection(&mut self, policy: crate::SplitSelection) {
        self.params.split_selection = policy;
    }

    pub fn params_mut(&mut self) -> &mut PartitionForestParams {
        self.fitted.take();
        &mut self.params
    }

    pub fn fitted_state(&self) -> Option<&PartitionForestFittedState> {
        self.fitted.as_ref()
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Encodes this estimator as the canonical Partition Forest V0 artifact.
    pub fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        <Self as ModelPersistence>::to_bytes(self, options)
    }

    /// Loads a canonical Partition Forest artifact after bounded validation.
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
        self.with_query(x, Some(over), Self::conditional_for_dataset)
    }

    fn conditional_for_dataset(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        let members = self.fitted_members()?;
        let schema = members
            .first()
            .ok_or(PredictError::NotFitted)?
            .predictor()
            .shared_schema();
        Ok(crate::ConditionalDistributions::new(
            Arc::clone(schema),
            self.shared_laws(dataset)?,
            self.params.n_jobs.clone(),
        ))
    }

    fn shared_laws(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Arc<PiecewiseConstantDistribution>>, PredictError> {
        let per_tree = self
            .fitted_members()?
            .par_iter()
            .map(|m| m.predictor().shared_distributions(dataset))
            .collect::<Result<Vec<_>, _>>()?;
        let mut mixtures = HashMap::new();
        Ok((0..dataset.n_rows())
            .map(|row| {
                // Member laws are interned by reachable leaves and live throughout this batch.
                let signature: Vec<_> = per_tree
                    .iter()
                    .map(|tree| Arc::as_ptr(&tree[row]))
                    .collect();
                let law = mixtures.entry(signature).or_insert_with(|| {
                    let parts = per_tree
                        .iter()
                        .map(|tree| tree[row].as_ref())
                        .collect::<Vec<_>>();
                    Arc::new(PiecewiseConstantDistribution::ensemble(&parts))
                });
                Arc::clone(law)
            })
            .collect())
    }

    /// Evaluate one conditional density per paired feature and target row.
    pub fn predict_density(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            let predictor = self
                .fitted_members()?
                .first()
                .ok_or(PredictError::NotFitted)?
                .predictor();
            let dataset = predictor.schema().frame_query(x, Some(&[]))?;
            crate::predict::conditional::paired_density(
                self.fitted_members()?
                    .iter()
                    .map(|member| member.predictor()),
                &dataset,
                y,
                predictor.schema(),
            )
        })
    }

    /// Predict ensemble-averaged conditional distributions for every row.
    ///
    /// Returns one [`PiecewiseConstantDistribution`] per row, formed by
    /// merging the per-tree leaf distributions via
    /// [`PiecewiseConstantDistribution::ensemble`].
    pub fn predict_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        self.predict_proba_marginal(x, &[])
    }

    pub fn predict_proba_marginal(
        &self,
        x: &PTFrame,
        over: &[String],
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        self.with_query(x, Some(over), |forest, dataset| {
            Ok(forest
                .shared_laws(dataset)?
                .into_iter()
                .map(|law| law.as_ref().clone())
                .collect())
        })
    }

    /// Return one conditional distribution per tree and observation.
    pub fn predict_trees_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<PiecewiseConstantDistribution>>, PredictError> {
        self.with_query(x, Some(&[]), Self::tree_laws)
    }

    fn tree_laws(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<PiecewiseConstantDistribution>>, PredictError> {
        self.fitted_members()?
            .par_iter()
            .map(|member| member.predictor().predict_distributions(dataset))
            .collect()
    }

    /// Predict ensemble-averaged mean vectors for every row.
    pub fn predict_mean_vectors(&self, x: &PTFrame) -> Result<Vec<MeanVector>, PredictError> {
        self.with_query(x, Some(&[]), Self::means_for_dataset)
    }

    /// Feature importances aggregated across all trees.
    ///
    /// Each tree's importances are summed. If `normalize` is true, the
    /// result sums to 1.0.
    pub fn feature_importances(
        &self,
        normalize: bool,
    ) -> Result<HashMap<String, f64>, PredictError> {
        let members = self.fitted_members()?;

        let mut importances: HashMap<String, f64> = HashMap::new();
        for member in members {
            for (col, gain) in member
                .diagnostics()
                .feature_importances(member.predictor().schema(), false)
            {
                *importances.entry(col).or_insert(0.0) += gain;
            }
        }

        if normalize && !importances.is_empty() {
            let total: f64 = importances.values().sum();
            if total > 0.0 {
                for v in importances.values_mut() {
                    *v /= total;
                }
            }
        }

        Ok(importances)
    }

    /// Per tree, the leaf indices reachable by each row's **features alone**.
    ///
    /// Returns `Vec<Vec<Vec<usize>>>` indexed `[tree][row] -> leaves`. Trees
    /// that split on the target reach several leaves per row; see
    /// [`PartitionTree::apply_x`](crate::PartitionTree::apply_x).
    pub fn apply_x(&self, x: &PTFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.with_query(x, None, Self::leaves_for_dataset)
    }

    fn leaves_for_dataset(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.fitted_members()?
            .par_iter()
            .map(|member| member.predictor().apply_x(dataset))
            .collect()
    }

    /// Per tree, the leaf index for each row's **joint (x, y)** position.
    ///
    /// Returns `Vec<Vec<Vec<usize>>>` indexed `[tree][row] -> leaves`. See
    /// [`PartitionTree::apply_xy`](crate::PartitionTree::apply_xy) for how `y`
    /// is named and validated.
    pub fn apply_xy(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.params
            .n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(
        &self,
        x: &PTFrame,
        y: &PTFrame,
    ) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        let members = self.fitted_members()?;
        // An empty forest has no target schema to validate against, so it
        // would silently accept any y and return an empty result. Treat it as
        // unfitted rather than swallowing the input error.
        let predictor = members.first().ok_or(PredictError::NotFitted)?.predictor();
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

        members
            .par_iter()
            .map(|member| member.predictor().apply_xy(&dataset))
            .collect()
    }

    /// Number of fitted trees (0 if not fitted).
    pub fn n_trees(&self) -> usize {
        self.fitted
            .as_ref()
            .map_or(0, |state| state.members().len())
    }

    pub fn research_diagnostics(
        &self,
    ) -> Result<Vec<&PartitionResearchDiagnostics>, ResearchDiagnosticsError> {
        let state = self
            .fitted
            .as_ref()
            .ok_or(ResearchDiagnosticsError::NotFitted)?;
        state
            .members()
            .iter()
            .map(PartitionTreeFittedState::research_diagnostics)
            .collect()
    }

    // ── Internal helpers ───────────────────────────────────────────────

    fn fitted_members(&self) -> Result<&[PartitionTreeFittedState], PredictError> {
        self.fitted
            .as_ref()
            .map(PartitionForestFittedState::members)
            .ok_or(PredictError::NotFitted)
    }

    fn with_query<T: Send>(
        &self,
        x: &PTFrame,
        over: Option<&[String]>,
        query: impl FnOnce(&Self, &dyn DatasetView) -> Result<T, PredictError> + Send,
    ) -> Result<T, PredictError> {
        self.params.n_jobs.install(PredictError::InvalidInput, || {
            let schema = self.fitted_state().ok_or(PredictError::NotFitted)?.schema();
            let dataset = schema.frame_query(x, over)?;
            query(self, &dataset)
        })
    }

    fn means_for_dataset(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<MeanVector>, PredictError> {
        Ok(self
            .shared_laws(dataset)?
            .par_iter()
            .map(|law| law.mean_vector())
            .collect())
    }

    fn fit_dataset(&self, dataset: &dyn DatasetView) -> Result<Self, FitError> {
        if self.params.n_estimators == 0 {
            return Err(FitError::InvalidInput(
                "n_estimators must be at least 1".to_string(),
            ));
        }
        crate::loss::validate_leaf_smoothing(self.params.leaf_smoothing_lambda)
            .map_err(FitError::InvalidInput)?;
        crate::tree_builder::validate_sampling_fraction(
            "col_subsample_per_node",
            self.params.col_subsample_per_node,
        )?;
        validate_max_bins("x_max_bins", self.params.x_max_bins).map_err(FitError::InvalidInput)?;
        let prediction_schema = Arc::new(
            PredictionSchema::from_training(dataset, &self.params.dtype_overrides, &HashMap::new())
                .map_err(save_as_fit)?,
        );
        // ── 4. Build trees in parallel ────────────────────────────────
        let base_seed = self.params.seed.unwrap_or(42);
        let config_template = self.build_config();
        // Bin once for the whole forest: every tree sees the same dataset, so
        // per-tree binning would repeat identical work `n_estimators` times.
        let histogram = match self.params.x_split_backend {
            XSplitBackend::Histogram => Some(
                HistogramXSplitStrategy::fit(dataset, self.params.x_max_bins)
                    .map_err(FitError::InvalidInput)?,
            ),
            XSplitBackend::Exact => None,
        };
        let registry = Arc::new(DTypeRegistry::default());
        // Clone the loss non-destructively so `self.loss` is preserved for
        // future `fit` calls and so we can return it in the fitted struct.
        let loss_factory: Box<dyn LossFunc> = self
            .params
            .loss
            .as_deref()
            .map(|l| l.clone_box())
            .unwrap_or_else(|| Box::new(SplitObjective::Nll));

        #[cfg(test)]
        let builder_lifetime_probe = self.builder_lifetime_probe.clone();
        let fitted_members = (0..self.params.n_estimators)
            .into_par_iter()
            .map(|idx| {
                let config = TreeBuilderConfig {
                    split_selection: config_template.split_selection,
                    reference: config_template.reference,
                    max_leaves: config_template.max_leaves,
                    max_x_splits: config_template.max_x_splits,
                    max_y_splits: config_template.max_y_splits,
                    boundaries_expansion_factor: config_template.boundaries_expansion_factor,
                    restrictions: config_template.restrictions.clone(),
                    row_subsampling_per_tree: config_template.row_subsampling_per_tree,
                    row_subsampling_per_tree_with_replacement: config_template
                        .row_subsampling_per_tree_with_replacement,
                    col_subsample_per_tree: config_template.col_subsample_per_tree,
                    col_subsample_per_node: config_template.col_subsample_per_node,
                    max_candidate_split_points: config_template.max_candidate_split_points,
                    seed: Some((base_seed + idx) as u64),
                    x_split_backend: config_template.x_split_backend,
                    x_histogram: config_template.x_histogram,
                };
                let loss: Box<dyn LossFunc> = loss_factory.clone_box();
                let builder = TreeBuilder::new(config, loss, Arc::clone(&registry))?;
                let tree = match &histogram {
                    // Passing the shared strategy short-circuits the per-tree
                    // binning `build` would otherwise do from the config.
                    Some(strategy) => builder.build_with_x_strategy(dataset, strategy),
                    None => builder.build(dataset),
                };
                #[cfg(not(test))]
                let pending = PendingBuilderTree::new(tree);
                #[cfg(test)]
                let pending = PendingBuilderTree::new(tree, builder_lifetime_probe.as_ref());
                pending
                    .compact(Arc::clone(&prediction_schema))
                    .map_err(save_as_fit)
            })
            .collect::<Result<Vec<_>, FitError>>()?;

        // ── 5. Join already-compact members in indexed order ─────────
        let mut fitted =
            PartitionForestFittedState::try_from_compact_members(prediction_schema, fitted_members)
                .map_err(save_as_fit)?;

        fitted.smooth_leaves(
            self.params.leaf_smoothing_lambda,
            self.params.reference_measure,
        );
        Ok(PartitionForest {
            params: self.params.clone(),
            fitted: Some(fitted),
            #[cfg(test)]
            builder_lifetime_probe: self.builder_lifetime_probe.clone(),
        })
    }

    /// Build a `TreeBuilderConfig` from our fields.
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
            seed: None, // seed is set per-tree in _fit_impl
            x_split_backend: self.params.x_split_backend,
            x_histogram: XHistogramConfig {
                max_bins: self.params.x_max_bins,
            },
        }
    }

    /// Merge per-tree pdf segments for one sample into non-overlapping intervals.
    ///
    /// `segments` — `(density, low, high)` tuples, one per tree per sample (each
    /// sample maps to exactly one leaf per tree, so exactly one segment per tree).
    /// `n_trees` — uniform weight divisor: weight per tree = 1 / n_trees.
    ///
    /// Returns sorted, non-overlapping `(merged_density, low, high)` tuples with
    /// strictly positive density, ready to pass to Python `IntervalDistribution`.
    pub(crate) fn merge_segments_for_sample(
        segments: &[(f64, f64, f64)],
        n_trees: f64,
    ) -> Vec<(f64, f64, f64)> {
        Self::merge_segments_for_sample_with_tolerance(
            segments,
            n_trees,
            Self::CONTINUOUS_MERGE_TOLERANCE,
        )
    }

    pub(crate) fn merge_segments_for_sample_with_tolerance(
        segments: &[(f64, f64, f64)],
        n_trees: f64,
        epsilon: f64,
    ) -> Vec<(f64, f64, f64)> {
        if segments.is_empty() {
            return Vec::new();
        }
        debug_assert!(epsilon.is_finite() && epsilon >= 0.0);

        // Collect all boundary points
        let mut bps: Vec<f64> = Vec::with_capacity(2 * segments.len());
        for &(_, low, high) in segments {
            bps.push(low);
            bps.push(high);
        }
        bps.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        // Dedup with floating-point tolerance to avoid spurious sub-intervals
        bps.dedup_by(|a, b| (*a - *b).abs() <= epsilon);

        if bps.len() < 2 {
            return Vec::new();
        }

        let mut result = Vec::with_capacity(bps.len() - 1);

        for j in 0..bps.len() - 1 {
            let (low, high) = (bps[j], bps[j + 1]);
            if high <= low + epsilon {
                continue;
            }
            // With exact cuts the left endpoint selects the segment even if there is
            // no representable midpoint between adjacent floating-point boundaries.
            let probe = if epsilon == 0.0 {
                low
            } else {
                0.5 * (low + high)
            };

            let density: f64 = segments
                .iter()
                .filter(|&&(_, seg_low, seg_high)| seg_low <= probe && probe < seg_high)
                .map(|&(d, _, _)| d)
                .sum::<f64>()
                / n_trees;

            if density > 0.0 {
                result.push((density, low, high));
            }
        }

        result
    }

    fn quantized_merge_tolerance(resolution: f64) -> f64 {
        debug_assert!(resolution.is_finite() && resolution > 0.0);
        // A quantized physical interval contains at least one full bin. One
        // quarter of the resolution is therefore strictly below every valid
        // interval width; if the multiplication underflows, exact dedup (zero
        // tolerance) is still safe.
        Self::CONTINUOUS_MERGE_TOLERANCE.min(0.25 * resolution)
    }

    /// Merge pure-quantized segments using the same tree weights as the
    /// [`PiecewiseConstantDistribution::ensemble`] prediction path.
    ///
    /// A source tree's checked segments are normalized by that tree's raw
    /// total mass. The ensemble normalizes the combined
    /// raw cells, so its effective tree weight is `tree_mass / sum(tree_mass)`
    /// (and, when every raw mass is zero, its number of uniformly weighted
    /// cells). Densities are accumulated relative to the largest covering
    /// density so a finite convex combination cannot overflow.
    /// Merge per-tree continuous segments for one sample, weighting only the
    /// trees that actually carry mass.
    ///
    /// `pdf_segments` falls back to a uniform density for a distribution with
    /// no mass, so a zero-mass tree folded in blindly would cast a full vote —
    /// halving the real density and inventing mass where the mixture has none.
    /// Restricting the mixture to contributing trees matches
    /// [`PiecewiseConstantDistribution::ensemble`], which skips non-positive-mass
    /// sources and excludes them from `k`. When no tree has mass, every tree is
    /// kept so the uniform fallback still applies, again as `ensemble` does.
    ///
    /// [`PiecewiseConstantDistribution::ensemble`]: crate::predict::piecewise_distribution::PiecewiseConstantDistribution::ensemble
    pub(crate) fn merge_continuous_segments_for_sample(
        per_tree: &[TreeSegmentsWithMass<'_>],
        n_trees: f64,
    ) -> Vec<(f64, f64, f64)> {
        let contributing = per_tree.iter().filter(|(_, mass)| *mass > 0.0).count();
        let (segments, divisor): (Vec<(f64, f64, f64)>, f64) = if contributing > 0 {
            (
                per_tree
                    .iter()
                    .filter(|(_, mass)| *mass > 0.0)
                    .flat_map(|(segments, _)| segments.iter().copied())
                    .collect(),
                contributing as f64,
            )
        } else {
            (
                per_tree
                    .iter()
                    .flat_map(|(segments, _)| segments.iter().copied())
                    .collect(),
                n_trees,
            )
        };
        Self::merge_segments_for_sample(&segments, divisor)
    }

    fn merge_quantized_segments_for_sample(
        per_tree: &[TreeSegmentsWithMass<'_>],
        epsilon: f64,
    ) -> Vec<(f64, f64, f64)> {
        if per_tree.is_empty() {
            return Vec::new();
        }
        debug_assert!(epsilon.is_finite() && epsilon >= 0.0);

        // Each tree's segments are already normalised to integrate to 1
        // (`pdf_segments` / `quantized_mass_segments` divide by that tree's
        // own total mass), so a tree's total mass carries no information about
        // how much the mixture should weight it. Weighting by it re-applies a
        // normalisation that has already been done and skews the mixture
        // towards trees whose matched leaves happen to sit under a
        // higher-mass X-region. Weight every contributing tree by `1/k`, and
        // drop non-positive-mass trees from `k`, matching
        // `PiecewiseConstantDistribution::ensemble` and the continuous
        // `merge_segments_for_sample`.
        let has_positive_mass = per_tree.iter().any(|(_, mass)| *mass > 0.0);
        let raw_weights: Vec<f64> = per_tree
            .iter()
            .map(|(segments, mass)| {
                if has_positive_mass {
                    if *mass > 0.0 { 1.0 } else { 0.0 }
                } else {
                    segments.len() as f64
                }
            })
            .collect();
        let max_weight = raw_weights.iter().copied().fold(0.0_f64, f64::max);
        if max_weight <= 0.0 {
            return Vec::new();
        }
        let scaled_weight_sum: f64 = raw_weights.iter().map(|weight| weight / max_weight).sum();
        let tree_weights: Vec<f64> = raw_weights
            .iter()
            .map(|weight| (weight / max_weight) / scaled_weight_sum)
            .collect();

        let mut bps: Vec<f64> = per_tree
            .iter()
            .flat_map(|(segments, _)| segments.iter().flat_map(|&(_, low, high)| [low, high]))
            .collect();
        bps.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        bps.dedup_by(|a, b| (*a - *b).abs() <= epsilon);

        if bps.len() < 2 {
            return Vec::new();
        }

        let mut result = Vec::with_capacity(bps.len() - 1);
        for bounds in bps.windows(2) {
            let (low, high) = (bounds[0], bounds[1]);
            if high <= low + epsilon {
                continue;
            }
            let sum = low + high;
            let midpoint = if sum.is_finite() {
                0.5 * sum
            } else {
                low + 0.5 * (high - low)
            };

            let max_density = per_tree
                .iter()
                .flat_map(|(segments, _)| segments.iter())
                .filter(|&&(_, seg_low, seg_high)| seg_low <= midpoint && midpoint < seg_high)
                .map(|&(density, _, _)| density)
                .fold(0.0_f64, f64::max);
            if max_density <= 0.0 {
                continue;
            }

            let scaled_density: f64 = per_tree
                .iter()
                .zip(&tree_weights)
                .map(|((segments, _), tree_weight)| {
                    let tree_density: f64 = segments
                        .iter()
                        .filter(|&&(_, seg_low, seg_high)| {
                            seg_low <= midpoint && midpoint < seg_high
                        })
                        .map(|&(density, _, _)| density / max_density)
                        .sum();
                    tree_weight * tree_density
                })
                .sum();
            // The per-tree target cells are disjoint, so this is a convex
            // combination and cannot mathematically exceed `max_density`.
            // Clamp the last-bit overshoot of floating-point weight sums to
            // keep that finite-density guarantee mechanical as well.
            let density = max_density * scaled_density.min(1.0);

            if density > 0.0 {
                result.push((density, low, high));
            }
        }

        result
    }

    /// Predict merged piecewise-constant segment arrays for all samples.
    ///
    /// Returns four flat arrays in CSR style:
    /// - `densities[offsets[i]..offsets[i+1]]` — raw densities for sample i
    /// - `lows[offsets[i]..offsets[i+1]]`     — interval lower bounds
    /// - `highs[offsets[i]..offsets[i+1]]`    — interval upper bounds
    /// - `offsets` — length `n_samples + 1`
    ///
    /// Segments for each sample are sorted by lower bound and non-overlapping.
    /// Densities are not normalized (Python `IntervalDistribution` normalizes
    /// internally via total mass = Σ density × width).
    ///
    /// Quantized targets are supported when their physical interval bounds are
    /// coherently representable as `f64`. Otherwise this returns
    /// [`PredictError::InvalidInput`] rather than emitting misleading triples.
    pub fn predict_proba_merged_segments(
        &self,
        x: &PTFrame,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>), PredictError> {
        self.predict_proba_merged_segments_marginal(x, &[])
    }

    pub fn predict_proba_merged_segments_marginal(
        &self,
        x: &PTFrame,
        over: &[String],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>), PredictError> {
        self.with_query(x, Some(over), Self::segments_for_dataset)
    }

    fn segments_for_dataset(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>), PredictError> {
        let members = self.fitted_members()?;
        let n_samples = dataset.n_rows();
        let n_trees = members.len() as f64;

        // Parallel per-tree: collect segments for all samples
        type SegmentsWithResolutionAndMass = (Vec<(f64, f64, f64)>, Option<f64>, f64);
        let per_tree: Vec<Vec<SegmentsWithResolutionAndMass>> = members
            .par_iter()
            .map(|member| -> Result<_, PredictError> {
                member
                    .predictor()
                    .predict_distributions(dataset)?
                    .into_iter()
                    .map(|dist| {
                        let quantized_resolution = dist.quantized_resolution().ok();
                        let total_mass = dist.total_mass();
                        let segments = dist.checked_pdf_segments().map_err(|error| {
                            PredictError::InvalidInput(format!(
                                "cannot merge predicted distribution into physical PDF segments: {error}"
                            ))
                        })?;
                        Ok((segments, quantized_resolution, total_mass))
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;

        // A fitted forest has one shared target schema. Pure quantized targets
        // use a sub-bin tolerance; continuous, categorical, and mixed targets
        // use the continuous merge tolerance.
        let quantized_resolution = per_tree
            .first()
            .and_then(|tree_rows| tree_rows.first())
            .and_then(|(_, resolution, _)| *resolution);
        debug_assert!(per_tree.iter().flat_map(|tree_rows| tree_rows.iter()).all(
            |(_, resolution, _)| match (quantized_resolution, *resolution) {
                (Some(expected), Some(actual)) => expected.to_bits() == actual.to_bits(),
                (None, None) => true,
                _ => false,
            }
        ));
        let quantized_merge_tolerance = quantized_resolution.map(Self::quantized_merge_tolerance);

        // Parallel per-sample: merge segments from all trees
        let merged: Vec<Vec<(f64, f64, f64)>> = (0..n_samples)
            .into_par_iter()
            .map(|s| match quantized_merge_tolerance {
                Some(tolerance) => {
                    let sample_segs: Vec<TreeSegmentsWithMass<'_>> = per_tree
                        .iter()
                        .map(|tree_segs| (tree_segs[s].0.as_slice(), tree_segs[s].2))
                        .collect();
                    Self::merge_quantized_segments_for_sample(&sample_segs, tolerance)
                }
                None => {
                    let sample_segs: Vec<TreeSegmentsWithMass<'_>> = per_tree
                        .iter()
                        .map(|tree_segs| (tree_segs[s].0.as_slice(), tree_segs[s].2))
                        .collect();
                    Self::merge_continuous_segments_for_sample(&sample_segs, n_trees)
                }
            })
            .collect();

        // Flatten into CSR arrays
        let total: usize = merged.iter().map(|v| v.len()).sum();
        let mut densities = Vec::with_capacity(total);
        let mut lows = Vec::with_capacity(total);
        let mut highs = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(n_samples + 1);
        offsets.push(0usize);

        for sample_segs in &merged {
            for &(d, l, h) in sample_segs {
                densities.push(d);
                lows.push(l);
                highs.push(h);
            }
            offsets.push(densities.len());
        }

        Ok((densities, lows, highs, offsets))
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[cfg(test)]
mod merge_tests {
    use super::PartitionForest;
    use crate::conf::target_name;

    #[test]
    fn continuous_merge_excludes_zero_mass_trees_like_ensemble() {
        use crate::predict::ConditionedCell;
        use crate::predict::piecewise_distribution::PiecewiseConstantDistribution;
        use crate::rule::DynRule;
        use crate::rules::ContinuousInterval;
        use std::collections::HashMap;

        fn cell(low: f64, high: f64, mass: f64) -> ConditionedCell {
            let mut rules: HashMap<String, Box<dyn DynRule>> = HashMap::new();
            rules.insert(
                target_name("y1"),
                Box::new(ContinuousInterval::new(
                    low,
                    high,
                    true,
                    true,
                    Some((0.0, 10.0)),
                    true,
                )),
            );
            ConditionedCell::new(rules, mass)
        }

        // tree A: all mass on [0,2). tree B: zero total mass, cells on [8,10).
        let a = PiecewiseConstantDistribution::from_cells(vec![cell(0.0, 2.0, 1.0)]);
        let b = PiecewiseConstantDistribution::from_cells(vec![cell(8.0, 10.0, 0.0)]);

        let ensembled = PiecewiseConstantDistribution::ensemble(&[&a, &b]).pdf_segments();
        let (a_segs, b_segs) = (a.pdf_segments(), b.pdf_segments());
        let merged = PartitionForest::merge_continuous_segments_for_sample(
            &[
                (a_segs.as_slice(), a.total_mass()),
                (b_segs.as_slice(), b.total_mass()),
            ],
            2.0,
        );

        let density_at = |segs: &[(f64, f64, f64)], y: f64| -> f64 {
            segs.iter()
                .filter(|&&(_, l, h)| l <= y && y < h)
                .map(|&(d, _, _)| d)
                .sum()
        };
        // Total mass agrees either way, so only the per-point densities
        // expose the disagreement.
        for probe in [1.0_f64, 9.0_f64] {
            assert!(
                (density_at(&ensembled, probe) - density_at(&merged, probe)).abs() < 1e-12,
                "density disagreement at y={probe}: ensemble={} merged={}",
                density_at(&ensembled, probe),
                density_at(&merged, probe)
            );
        }
        // The zero-mass tree must not invent density where the mixture has none.
        assert_eq!(density_at(&merged, 9.0), 0.0);
    }

    #[test]
    fn test_single_segment_passthrough() {
        // One tree, one segment → same segment with density / 1
        let segs = vec![(0.5_f64, 0.0_f64, 2.0_f64)]; // (density, low, high)
        let result = PartitionForest::merge_segments_for_sample(&segs, 1.0);
        assert_eq!(result.len(), 1);
        let (d, l, h) = result[0];
        assert!((d - 0.5).abs() < 1e-10, "density={d}");
        assert!((l - 0.0).abs() < 1e-10);
        assert!((h - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_two_non_overlapping_trees() {
        // Tree 1: [0, 1] density=1.0, Tree 2: [2, 4] density=0.5
        // After merge (weight 0.5 each):
        //   [0,1] → 1.0/2 = 0.5
        //   [2,4] → 0.5/2 = 0.25
        let segs = vec![(1.0_f64, 0.0_f64, 1.0_f64), (0.5_f64, 2.0_f64, 4.0_f64)];
        let result = PartitionForest::merge_segments_for_sample(&segs, 2.0);
        assert_eq!(
            result.len(),
            2,
            "expected 2 non-overlapping output segments"
        );
        // Sorted by low
        let (d0, l0, h0) = result[0];
        let (d1, l1, h1) = result[1];
        assert!((l0 - 0.0).abs() < 1e-10 && (h0 - 1.0).abs() < 1e-10);
        assert!((d0 - 0.5).abs() < 1e-10, "d0={d0}");
        assert!((l1 - 2.0).abs() < 1e-10 && (h1 - 4.0).abs() < 1e-10);
        assert!((d1 - 0.25).abs() < 1e-10, "d1={d1}");
    }

    #[test]
    fn test_two_overlapping_trees() {
        // Tree 1: [0, 2] density=0.5 (vol=2, mass=1)
        // Tree 2: [1, 3] density=0.5 (vol=2, mass=1)
        // Expected sub-intervals:
        //   [0,1] → only tree1 → 0.5/2 = 0.25
        //   [1,2] → both → (0.5+0.5)/2 = 0.5
        //   [2,3] → only tree2 → 0.5/2 = 0.25
        let segs = vec![(0.5_f64, 0.0_f64, 2.0_f64), (0.5_f64, 1.0_f64, 3.0_f64)];
        let result = PartitionForest::merge_segments_for_sample(&segs, 2.0);
        assert_eq!(result.len(), 3);
        let (d0, l0, h0) = result[0];
        let (d1, l1, h1) = result[1];
        let (d2, l2, h2) = result[2];
        assert!((l0 - 0.0).abs() < 1e-10 && (h0 - 1.0).abs() < 1e-10);
        assert!((d0 - 0.25).abs() < 1e-10, "d0={d0}");
        assert!((l1 - 1.0).abs() < 1e-10 && (h1 - 2.0).abs() < 1e-10);
        assert!((d1 - 0.50).abs() < 1e-10, "d1={d1}");
        assert!((l2 - 2.0).abs() < 1e-10 && (h2 - 3.0).abs() < 1e-10);
        assert!((d2 - 0.25).abs() < 1e-10, "d2={d2}");
    }

    #[test]
    fn test_identical_trees_density_doubles() {
        // Two trees, same interval [0, 1] density=1.0 each
        // Merged: one segment [0,1] with density (1+1)/2 = 1.0, integral = 1.0
        let segs = vec![(1.0_f64, 0.0_f64, 1.0_f64), (1.0_f64, 0.0_f64, 1.0_f64)];
        let result = PartitionForest::merge_segments_for_sample(&segs, 2.0);
        assert_eq!(result.len(), 1);
        let (d, l, h) = result[0];
        let integral = d * (h - l);
        assert!((integral - 1.0).abs() < 1e-10, "integral={integral}");
    }
}

// ---------------------------------------------------------------------------
// Default trait
// ---------------------------------------------------------------------------

impl Default for PartitionForest {
    fn default() -> Self {
        Self::with_defaults()
    }
}

// ---------------------------------------------------------------------------
// Fitting and prediction
// ---------------------------------------------------------------------------

impl crate::PredictDistribution for PartitionForest {
    fn predict_distribution(
        &self,
        x: &PTFrame,
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        self.predict_marginal(x, &[])
    }
}

impl EstimatorCapabilities for PartitionForest {
    const NAME: &'static str = "PartitionForest";
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm] =
        &[OutcomeForm::Point, OutcomeForm::QuantizedInterval];
}

impl PartitionForest {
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
        self.with_query(x, Some(&[]), |forest, dataset| {
            let means = forest.means_for_dataset(dataset)?;
            forest
                .fitted_members()?
                .first()
                .ok_or(PredictError::NotFitted)?
                .predictor()
                .mean_vectors_to_frame(&means)
        })
    }
}

fn save_as_fit(error: SaveError) -> FitError {
    FitError::InvalidInput(format!("failed to construct compact fitted state: {error}"))
}

#[cfg(test)]
mod x_split_tests {
    use super::*;
    use crate::DEFAULT_HISTOGRAM_MAX_BINS;

    fn make_step_xy(n: usize, step_at: f64) -> (PTFrame, PTFrame) {
        let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x1
            .iter()
            .map(|&v| if v < step_at { 2.0 } else { 4.0 })
            .collect();
        (
            PTFrame::from_columns([(
                "x1",
                Arc::new(arrow_array::Float64Array::from(x1)) as arrow_array::ArrayRef,
            )])
            .unwrap(),
            PTFrame::from_columns([(
                "y",
                Arc::new(arrow_array::Float64Array::from(y)) as arrow_array::ArrayRef,
            )])
            .unwrap(),
        )
    }

    fn first_x_gain(forest: &PartitionForest) -> f64 {
        forest
            .research_diagnostics()
            .expect("forest must retain direct-fit diagnostics")[0]
            .split_history()
            .iter()
            .find(|s| s.col_name == "x1")
            .map(|s| s.gain)
            .expect("the step data must produce an x1 split")
    }

    #[test]
    fn x_split_backend_defaults_to_histogram() {
        let forest = PartitionForest::with_defaults();
        assert_eq!(forest.params().x_split_backend, XSplitBackend::Histogram);
        assert_eq!(forest.params().x_max_bins, DEFAULT_HISTOGRAM_MAX_BINS);
    }

    #[test]
    fn histogram_backend_reaches_every_tree_builder() {
        let (x, y) = make_step_xy(64, 10.0);

        let mut exact = PartitionForest::with_defaults();
        exact.params_mut().x_split_backend = XSplitBackend::Exact;
        exact.params_mut().n_estimators = 1;
        exact.params_mut().max_leaves = 4;
        exact.params_mut().row_subsampling_per_tree = None;
        let exact = exact.fit(&x, &y, None).expect("exact fit should succeed");

        let mut coarse = PartitionForest::with_defaults();
        coarse.params_mut().n_estimators = 1;
        coarse.params_mut().max_leaves = 4;
        coarse.params_mut().row_subsampling_per_tree = None;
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

    #[test]
    fn forest_fit_compacts_and_drops_each_builder_inside_the_indexed_worker() {
        let (x, y) = make_step_xy(64, 10.0);
        let probe = Arc::new(BuilderTreeLifetimeProbe::default());
        let mut forest = PartitionForest::with_defaults();
        forest.params_mut().n_estimators = 4;
        forest.params_mut().max_leaves = 4;
        forest.params_mut().row_subsampling_per_tree = None;
        forest.builder_lifetime_probe = Some(Arc::clone(&probe));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        let fitted = pool.install(|| forest.fit(&x, &y, None)).unwrap();

        assert_eq!(fitted.fitted_state().unwrap().members().len(), 4);
        assert_eq!(probe.created.load(std::sync::atomic::Ordering::SeqCst), 4);
        assert_eq!(probe.dropped.load(std::sync::atomic::Ordering::SeqCst), 4);
        assert_eq!(
            probe.peak_live.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "one-thread indexed fit must compact/drop one builder before building the next"
        );
    }
}
