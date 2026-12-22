//! `FlowPartitionTree`: the stacked-flow estimator (scalar continuous outcome).

use std::collections::HashMap;
use std::sync::Arc;

use crate::PTFrame;
use arrow_array::{ArrayRef, Float64Array};
use rand::RngCore;
use rand::SeedableRng;
use rand::prelude::SliceRandom;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::api::{EstimatorCapabilities, FitError, OutcomeForm, PredictError};
use crate::frame::{ContinuousSupport, FieldSemantics};

use crate::binning::{default_max_bins, validate_max_bins};
use crate::conf::{original_target_name, target_name};
use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::dtype_plugin::{ContinuousPlugin, DTypeRegistry};
use crate::flow::base_cdf::{BaseCdf, BaseCdfKind};
use crate::flow::evidence::{project_interval, read_intervals};
use crate::flow::interval_state::ProjectedObservation;
use crate::flow::member::{
    FlowMember, MemberFitInputs, ProjectedMemberFitInputs, ValidationInputs, fit_member,
    fit_projected_member,
};
use crate::flow::outcome_base::{
    FlowOutcomeBase, QUANTIZED_FLOW_OUTSIDE_FITTED_DOMAIN_ERROR, QuantizedFlowBase,
};
use crate::flow::pair_candidates::PairMidpointCandidates;
use crate::flow::predict;
use crate::flow::projected_split::ProjectedTargetCandidatePolicy;
use crate::flow::quantized_predict;
use crate::flow::split_gain::{FlowAwareSplitObjective, FlowSplitGainMode};
use crate::flow::transport::PiecewiseLinearMap;
use crate::flow::validation::ValidationData;
use crate::flow::{QuantizedRunBatch, QuantizedRunDistribution};
use crate::learning_rate::LearningRateSchedule;
use crate::loss::{LossFunc, SplitObjective};
use crate::predict::PiecewiseConstantDistribution;
use crate::predict::conditioned_cell::ConditionedCell;
use crate::rule::DynRule;
use crate::rules::ContinuousInterval;
use crate::split_result::SplitKind;
use crate::tree_builder::{TreeBuilderConfig, validate_sampling_fraction};
pub use crate::validation::ValidationCriterion;
use crate::x_split::XSplitBackend;
use crate::x_split::histogram::HistogramXSplitStrategy;

const FLOW_LAYER_SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
const FLOW_MEMBER_SEED_STRIDE: u64 = 0xD1B5_4A32_D192_ED03;

fn member_seed(resolved_seed: Option<u64>, member_index: usize) -> Option<u64> {
    resolved_seed
        .map(|seed| seed.wrapping_add((member_index as u64).wrapping_mul(FLOW_MEMBER_SEED_STRIDE)))
}

fn projected_policy(
    pair_budget: Option<usize>,
    seed: Option<u64>,
) -> ProjectedTargetCandidatePolicy {
    match pair_budget {
        Some(max_pairs) => ProjectedTargetCandidatePolicy::RandomPairs {
            seed: seed.expect("random pairs require a resolved fit seed"),
            max_pairs,
        },
        None => ProjectedTargetCandidatePolicy::Exhaustive,
    }
}

fn default_flow_n_members() -> usize {
    5
}

fn default_flow_member_pair_budget() -> Option<usize> {
    Some(32)
}

fn default_flow_n_exhaustive_members() -> usize {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FlowTargetKind {
    Continuous,
    QuantizedContinuous {
        resolution: f64,
        domain_idx: (i64, i64),
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowPartitionTree {
    // Flow knobs
    pub n_rounds: usize,
    /// Number of complete flow members.
    pub n_members: usize,
    /// How many leading members use exhaustive target candidates; the remaining
    /// `n_members - n_exhaustive_members` use random pairs. Must not exceed
    /// `n_members`. Zero gives an ensemble of random-pair members only.
    /// Row and feature subsampling decorrelate exhaustive members.
    pub n_exhaustive_members: usize,
    /// Maximum random-pair candidates per node in random-pair members (default 32).
    /// Each pair of observations proposes its midpoint. For quantized targets,
    /// draw each coordinate uniformly from its projected interval inside the node.
    /// `None` uses exhaustive candidates for every member. A supplied budget
    /// must be at least one.
    pub member_pair_budget: Option<usize>,
    pub learning_rate: LearningRateSchedule,
    pub leaf_smoothing_lambda: f64,
    /// Post-hoc lower bound applied to Flow segment densities after Bayesian
    /// smoothing and before per-query normalization.
    pub leaf_density_floor: f64,
    pub objective: SplitObjective,
    /// Select which fitted-leaf effects participate in cell-local split ranking.
    pub split_gain_mode: FlowSplitGainMode,
    pub base_cdf_kind: BaseCdfKind,
    pub base_cdf_knots: usize,
    /// Fractional support padding for affine, expanded marginal and quantized bases.
    pub boundaries_expansion_factor: f64,
    pub dtype_overrides: HashMap<String, LogicalDType>,
    // Per-layer tree growth
    pub max_depth: usize,
    pub max_leaves: usize,
    /// Maximum committed feature-side splits in each fitted layer tree.
    pub max_x_splits: Option<usize>,
    /// Maximum committed target-side splits in each fitted layer tree.
    pub max_y_splits: Option<usize>,
    pub min_samples_xy: f64,
    pub min_samples_x: f64,
    pub min_samples_y: f64,
    pub min_samples_split: f64,
    pub min_gain: f64,
    pub min_volume_fraction: f64,
    pub max_candidate_split_points: Option<usize>,
    /// Policy for choosing among admitted splits at a leaf.
    pub split_selection: crate::SplitSelection,
    pub x_split_backend: XSplitBackend,
    pub x_max_bins: usize,
    pub row_subsampling_per_tree: Option<f64>,
    pub row_subsampling_per_tree_with_replacement: bool,
    /// Fraction of the layer’s available features considered at each node.
    pub col_subsample_per_node: Option<f64>,
    /// Fraction of features available throughout one layer.
    pub col_subsample_per_tree: Option<f64>,
    pub seed: Option<u64>,
    // Early stopping. The holdout is excluded from tree statistics but included
    // in the shared outcome-base and histogram-boundary setup.
    pub validation_fraction: Option<f64>,
    pub validation_criterion: ValidationCriterion,
    pub early_stopping_rounds: Option<usize>,
    /// Rebuild each selected path on all rows after early stopping.
    pub refit: bool,
    // Fitted state
    pub base_cdf: Option<FlowOutcomeBase>,
    pub target_kind: Option<FlowTargetKind>,
    pub feature_category_labels: Option<HashMap<String, Vec<String>>>,
    pub members: Vec<FlowMember>,
    pub y_col: Option<String>,
    pub feature_schema: Option<Vec<(String, LogicalDType)>>,
    pub n_jobs: crate::parallelism::WorkerBudget,
}

impl Default for FlowPartitionTree {
    fn default() -> Self {
        Self {
            n_jobs: Default::default(),
            n_rounds: 10_000,
            n_members: default_flow_n_members(),
            n_exhaustive_members: default_flow_n_exhaustive_members(),
            member_pair_budget: default_flow_member_pair_budget(),
            learning_rate: 0.1.into(),
            leaf_smoothing_lambda: 0.0,
            leaf_density_floor: 0.0,
            objective: SplitObjective::Nll,
            split_gain_mode: FlowSplitGainMode::Unconstrained,
            base_cdf_kind: BaseCdfKind::Affine,
            base_cdf_knots: 64,
            boundaries_expansion_factor: 0.05,
            dtype_overrides: HashMap::new(),
            max_depth: 4,
            max_leaves: usize::MAX,
            max_x_splits: None,
            max_y_splits: None,
            min_samples_xy: 0.0,
            min_samples_x: 1.0,
            min_samples_y: 1.0,
            min_samples_split: 2.0,
            min_gain: 0.0,
            min_volume_fraction: 0.0,
            max_candidate_split_points: None,
            split_selection: Default::default(),
            x_split_backend: XSplitBackend::default(),
            x_max_bins: default_max_bins(),
            row_subsampling_per_tree: None,
            row_subsampling_per_tree_with_replacement: false,
            col_subsample_per_tree: None,
            col_subsample_per_node: None,
            seed: None,
            validation_fraction: Some(0.15),
            validation_criterion: ValidationCriterion::Nll,
            early_stopping_rounds: Some(200),
            refit: false,
            base_cdf: None,
            target_kind: None,
            feature_category_labels: None,
            members: Vec::new(),
            y_col: None,
            feature_schema: None,
        }
    }
}

struct PreparedFlowFit {
    split: Option<(Vec<usize>, Vec<usize>)>,
    training_features: NativeDataset,
    validation_view: Option<NativeDataset>,
    target: PreparedFlowTarget,
    feature_category_labels: HashMap<String, Vec<String>>,
    histogram_strategy: Option<HistogramXSplitStrategy>,
    resolved_seed: Option<u64>,
}

struct PreparedFlowTarget {
    base: FlowOutcomeBase,
    train: TrainingData,
    validation: Option<ValidationData>,
}

enum TrainingData {
    Points(Vec<f64>),
    Projected(Vec<ProjectedObservation>),
}

impl PreparedFlowFit {
    fn validation_inputs(&self) -> Option<ValidationInputs<'_>> {
        Some(ValidationInputs {
            view: self.validation_view.as_ref()?,
            source_rows: self.split.as_ref().map(|(_, rows)| rows.as_slice()),
            data: self.target.validation.as_ref()?,
            base: &self.target.base,
        })
    }

    fn member_inputs(&self, registry: Arc<DTypeRegistry>) -> MemberFitInputs<'_> {
        let TrainingData::Points(train) = &self.target.train else {
            unreachable!("scalar member inputs require point training data")
        };
        MemberFitInputs {
            training_features: &self.training_features,
            initial_u_train: train,
            validation: self.validation_inputs(),
            x_strategy: self.histogram_strategy.as_ref(),
            registry,
            resolved_seed: self.resolved_seed,
        }
    }
}

impl crate::PredictDistribution for FlowPartitionTree {
    fn predict_distribution(
        &self,
        x: &PTFrame,
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        use super::conditional::{FlowConditionalBatch, FlowLaws};
        self.n_jobs.install(PredictError::InvalidInput, || {
            let target = self.y_col.clone().ok_or(PredictError::NotFitted)?;
            let base = self.base()?;
            let laws = match base {
                FlowOutcomeBase::Continuous(base) => FlowLaws::Continuous(
                    Arc::new(base.clone()),
                    self.ensemble_terminal_maps(x)?
                        .into_iter()
                        .map(Arc::new)
                        .collect(),
                ),
                FlowOutcomeBase::Quantized(_) => {
                    FlowLaws::Quantized(self.predict_quantized_proba_batch_in_pool(x)?)
                }
            };
            Ok(crate::ConditionalDistributions::from_batch(
                FlowConditionalBatch {
                    target,
                    dtype: base.logical_dtype(),
                    laws,
                },
            ))
        })
    }
}

impl EstimatorCapabilities for FlowPartitionTree {
    const NAME: &'static str = "FlowPartitionTree";
    const TARGET_DOMAINS: &'static [LogicalDType] = &[LogicalDType::Continuous];
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm] = &[
        OutcomeForm::Point,
        OutcomeForm::QuantizedInterval,
        OutcomeForm::ExplicitInterval,
    ];
}

impl FlowPartitionTree {
    /// Number of fitted flow members, or zero before fitting.
    pub fn n_members(&self) -> usize {
        self.members.len()
    }

    /// Retained layer count for each fitted member in fitted member order.
    ///
    /// Counts can differ between members when early stopping is enabled. With
    /// early stopping disabled, every fitted member retains exactly
    /// [`Self::n_rounds`] layers.
    pub fn member_layer_counts(&self) -> Vec<usize> {
        self.members.iter().map(FlowMember::n_layers).collect()
    }

    /// Retained per-layer learning rates, grouped in member-major order.
    ///
    /// The outer vector follows fitted member order, and each inner vector
    /// has one rate for every retained layer of that member.
    pub fn fitted_learning_rates(&self) -> Vec<Vec<f64>> {
        self.members
            .iter()
            .map(FlowMember::fitted_learning_rates)
            .collect()
    }

    /// Per-layer `(x_splits, y_splits)` counts in member-major order.
    pub fn fitted_split_counts(&self) -> Vec<Vec<(usize, usize)>> {
        self.members
            .iter()
            .map(|member| {
                member
                    .layers
                    .iter()
                    .map(|layer| {
                        layer.tree.split_history.iter().fold(
                            (0_usize, 0_usize),
                            |(x_splits, y_splits), record| match record.split_kind {
                                SplitKind::XSplit => (x_splits + 1, y_splits),
                                SplitKind::YSplit => (x_splits, y_splits + 1),
                            },
                        )
                    })
                    .collect()
            })
            .collect()
    }

    /// Validation-score histories in member-major order.
    ///
    /// The outer vector follows fitted member order. Each inner history
    /// contains all attempted layer scores, including the patience tail after
    /// the selected prefix. NLL histories contain cumulative mean validation negative log
    /// likelihood in transformed unit space. MAE histories contain exact mean
    /// absolute error of the predictive median in the original target units.
    /// CRPS histories contain the quantile-integrated approximation formed from
    /// exactly the ten midpoint levels `0.05, ..., 0.95` with factor `2 / 10`,
    /// also in the original target units. Quantized criteria use generalized
    /// lattice quantiles and score outcomes at their representatives.
    pub fn validation_losses(&self) -> Vec<Vec<f64>> {
        self.members
            .iter()
            .map(|member| member.validation_losses.clone())
            .collect()
    }

    pub fn target_kind(&self) -> Option<FlowTargetKind> {
        self.target_kind
    }

    pub fn quantized_resolution(&self) -> Option<f64> {
        match self.target_kind {
            Some(FlowTargetKind::QuantizedContinuous { resolution, .. }) => Some(resolution),
            _ => None,
        }
    }

    pub fn quantized_domain_indices(&self) -> Option<(i64, i64)> {
        match self.target_kind {
            Some(FlowTargetKind::QuantizedContinuous { domain_idx, .. }) => Some(domain_idx),
            _ => None,
        }
    }

    pub fn quantized_physical_domain(&self) -> Option<(f64, f64)> {
        match self.base_cdf.as_ref() {
            Some(FlowOutcomeBase::Quantized(base)) => base.physical_domain().ok(),
            _ => None,
        }
    }

    fn validation_size(
        &self,
        n_rows: usize,
        external_rows: Option<usize>,
    ) -> Result<Option<usize>, FitError> {
        let fraction = crate::validation::holdout_fraction(
            self.validation_fraction,
            self.early_stopping_rounds,
            external_rows.is_some(),
            0.5,
        )
        .map_err(FitError::InvalidInput)?;
        if fraction == 0.0 && external_rows.is_none() {
            return Ok(None);
        }
        if external_rows == Some(0) || (external_rows.is_none() && n_rows < 2) {
            return Err(FitError::InvalidInput(
                "validation requires nonempty training and validation sets".to_string(),
            ));
        }
        Ok(external_rows
            .is_none()
            .then(|| ((fraction * n_rows as f64).floor() as usize).max(1)))
    }

    /// Whether any per-layer tree construction consumes randomness.
    fn layer_randomness_enabled(&self) -> bool {
        self.row_subsampling_per_tree.is_some()
            || self
                .col_subsample_per_node
                .is_some_and(|fraction| fraction < 1.0)
            || self
                .col_subsample_per_tree
                .is_some_and(|fraction| fraction < 1.0)
    }

    /// Random-pair budget for one member: `None` while `member_index` falls in
    /// the leading exhaustive block.
    fn pair_budget_for(&self, member_index: usize) -> Option<usize> {
        self.member_pair_budget
            .filter(|_| member_index >= self.n_exhaustive_members)
    }

    fn resolved_fit_seed(&self) -> Option<u64> {
        match self.seed {
            Some(seed) => Some(seed),
            None if self.layer_randomness_enabled()
                || (self.member_pair_budget.is_some()
                    && self.n_members > self.n_exhaustive_members) =>
            {
                Some(StdRng::from_os_rng().next_u64())
            }
            None => None,
        }
    }

    fn layer_seed(&self, resolved_seed: Option<u64>, layer_index: usize) -> Option<u64> {
        if !self.layer_randomness_enabled() {
            return resolved_seed;
        }
        resolved_seed.map(|seed| {
            seed.wrapping_add((layer_index as u64).wrapping_mul(FLOW_LAYER_SEED_STRIDE))
        })
    }

    pub(crate) fn layer_loss(&self, eta: f64) -> Box<dyn LossFunc> {
        if self
            .split_gain_mode
            .is_active(self.leaf_smoothing_lambda, eta)
        {
            Box::new(FlowAwareSplitObjective::new(
                self.objective,
                self.split_gain_mode,
                self.leaf_smoothing_lambda,
                eta,
            ))
        } else {
            Box::new(self.objective)
        }
    }

    pub(crate) fn layer_builder_config(
        &self,
        resolved_seed: Option<u64>,
        layer_index: usize,
        eta: f64,
    ) -> TreeBuilderConfig {
        let mut cfg = TreeBuilderConfig::default();
        cfg.split_selection = self.split_selection;
        cfg.x_split_backend = self.x_split_backend;
        cfg.x_histogram.max_bins = self.x_max_bins;
        cfg.max_leaves = self.max_leaves;
        cfg.max_x_splits = self.max_x_splits;
        cfg.max_y_splits = self.max_y_splits;
        cfg.row_subsampling_per_tree = self.row_subsampling_per_tree;
        cfg.row_subsampling_per_tree_with_replacement =
            self.row_subsampling_per_tree_with_replacement;
        cfg.col_subsample_per_tree = self.col_subsample_per_tree;
        cfg.col_subsample_per_node = self.col_subsample_per_node;
        cfg.max_candidate_split_points = self.max_candidate_split_points;
        cfg.seed = self.layer_seed(resolved_seed, layer_index);
        cfg.boundaries_expansion_factor = 0.0;
        cfg.restrictions.max_depth = self.max_depth;
        cfg.restrictions.min_samples_xy = self.min_samples_xy;
        cfg.restrictions.min_samples_x = self.min_samples_x;
        cfg.restrictions.min_samples_y = self.min_samples_y;
        cfg.restrictions.min_samples_split = self.min_samples_split;
        cfg.restrictions.min_gain = if self
            .split_gain_mode
            .is_active(self.leaf_smoothing_lambda, eta)
            && self.min_gain == 0.0
        {
            f64::from_bits(1)
        } else {
            self.min_gain
        };
        cfg.restrictions.min_volume_fraction = self.min_volume_fraction;
        cfg
    }

    fn prepare_target(
        &self,
        rows: Observations,
        support: Option<ContinuousSupport>,
        split: Option<&(Vec<usize>, Vec<usize>)>,
        external: Option<&PTFrame>,
    ) -> Result<PreparedFlowTarget, FitError> {
        // The full input determines support, including an internal holdout.
        // A separate validation frame never contributes to this fit.
        let base = if let Some(bounds) = support {
            if self.base_cdf_kind != BaseCdfKind::Affine {
                return Err(FitError::InvalidInput(
                    "declared support requires an affine Flow base".into(),
                ));
            }
            let (lo, hi) = bounds.bounds();
            FlowOutcomeBase::Continuous(BaseCdf::Affine { lo, hi })
        } else {
            match &rows {
                Observations::Grid(values, spec) => FlowOutcomeBase::Quantized(
                    QuantizedFlowBase::fit(values, *spec, self.boundaries_expansion_factor)
                        .map_err(FitError::InvalidInput)?,
                ),
                Observations::Points(values) => FlowOutcomeBase::Continuous(BaseCdf::fit(
                    values,
                    self.base_cdf_kind,
                    self.base_cdf_knots,
                    self.boundaries_expansion_factor,
                )),
                Observations::Intervals(bounds) => {
                    if self.base_cdf_kind != BaseCdfKind::Affine {
                        return Err(FitError::InvalidInput(
                            "explicit intervals require an affine Flow base".into(),
                        ));
                    }
                    let low = bounds.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
                    let high = bounds.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
                    if low == high {
                        return Err(FitError::InvalidInput(
                            "constant interval target has no continuous support".into(),
                        ));
                    }
                    FlowOutcomeBase::Continuous(BaseCdf::fit(
                        &[low, high],
                        BaseCdfKind::Affine,
                        self.base_cdf_knots,
                        self.boundaries_expansion_factor,
                    ))
                }
            }
        };
        if let FlowOutcomeBase::Continuous(cdf) = &base {
            let (lo, hi) = (cdf.inverse(0.0), cdf.inverse(1.0));
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(FitError::InvalidInput(
                    "Flow support must have finite, ordered endpoints".into(),
                ));
            }
        }

        let (train, holdout) = if let Some((training, validation)) = split {
            (rows.take(training), Some(rows.take(validation)))
        } else {
            let holdout = external
                .map(|v| Observations::read_validation(v, base.logical_dtype(), support))
                .transpose()?;
            (rows, holdout)
        };
        let validation = holdout
            .map(|rows| {
                if matches!(rows, Observations::Intervals(_))
                    && self.base_cdf_kind != BaseCdfKind::Affine
                {
                    return Err(FitError::InvalidInput(
                        "explicit validation intervals require an affine Flow base".into(),
                    ));
                }
                rows.validation(
                    &base,
                    self.validation_criterion,
                    split.map(|(_, indices)| indices.as_slice()),
                )
            })
            .transpose()?;
        let train = train.project(
            &base,
            "target",
            split.map(|(indices, _)| indices.as_slice()),
        )?;
        Ok(PreparedFlowTarget {
            base,
            train,
            validation,
        })
    }

    fn prepare_fit(
        &self,
        x: &PTFrame,
        y: &PTFrame,
        resolved_seed: Option<u64>,
        external: Option<(&PTFrame, &PTFrame)>,
    ) -> Result<(String, PreparedFlowFit), FitError> {
        if let Some(name) = x
            .column_names()
            .find(|name| name.starts_with(crate::conf::TARGET_PREFIX))
        {
            return Err(FitError::InvalidInput(format!(
                "feature {name:?} uses the reserved target prefix"
            )));
        }
        if y.width() != 1 {
            return Err(FitError::InvalidInput(format!(
                "flow requires exactly one target column; got {}",
                y.width()
            )));
        }
        let y_name = y.batch().schema_ref().field(0).name().clone();
        let target_override = self
            .dtype_overrides
            .get(&target_name(&y_name))
            .or_else(|| self.dtype_overrides.get(&y_name))
            .copied();
        if x.height() != y.height() {
            return Err(FitError::InvalidInput(
                "x and y must have the same number of rows".into(),
            ));
        }
        if let Some((x_val, y_val)) = external {
            if x_val.height() != y_val.height() {
                return Err(FitError::InvalidInput(
                    "X_val and y_val must have the same number of rows".into(),
                ));
            }
            if x_val.column_names().ne(x.column_names())
                || y_val.column_names().ne(y.column_names())
            {
                return Err(FitError::InvalidInput(
                    "validation columns must match training columns".into(),
                ));
            }
        }
        let semantics = FieldSemantics::decode(y.batch().schema_ref().field(0))
            .map_err(FitError::InvalidInput)?;
        let rows = Observations::read(y, target_override, "target", &semantics)?;
        let n_validation = self.validation_size(y.height(), external.map(|(vx, _)| vx.height()))?;
        let split = n_validation.map(|size| holdout_indices(y.height(), size, resolved_seed));
        Ok((
            y_name,
            self.prepare_rows(x, rows, semantics.support, resolved_seed, split, external)?,
        ))
    }

    fn prepare_rows(
        &self,
        x: &PTFrame,
        rows: Observations,
        support: Option<ContinuousSupport>,
        resolved_seed: Option<u64>,
        split: Option<(Vec<usize>, Vec<usize>)>,
        external: Option<(&PTFrame, &PTFrame)>,
    ) -> Result<PreparedFlowFit, FitError> {
        let x_train_storage = split
            .as_ref()
            .map(|(training, _)| take_rows(x, training))
            .transpose()?;
        let x_train = x_train_storage.as_ref().unwrap_or(x);

        let target = self.prepare_target(
            rows,
            support,
            split.as_ref(),
            external.map(|(_, frame)| frame),
        )?;

        let feature_overrides = x
            .column_names()
            .filter_map(|name| {
                self.dtype_overrides
                    .get(name)
                    .map(|dtype| (name.to_owned(), *dtype))
            })
            .collect();
        let training_features = NativeDataset::presorted(x_train, &feature_overrides)
            .map_err(FitError::InvalidInput)?;
        let training_category_labels = training_features.category_labels();
        let histogram_strategy = match self.x_split_backend {
            XSplitBackend::Exact => None,
            XSplitBackend::Histogram => Some(match split.as_ref() {
                Some((training_indices, _)) => {
                    // Learn boundaries from the complete input, then compact only
                    // row routing to the post-holdout training-frame indexing.
                    let setup_features = NativeDataset::presorted(x, &feature_overrides)
                        .map_err(FitError::InvalidInput)?;
                    HistogramXSplitStrategy::fit_and_take_rows(
                        &setup_features,
                        self.x_max_bins,
                        training_indices,
                    )
                    .map_err(FitError::InvalidInput)?
                }
                None => HistogramXSplitStrategy::fit(&training_features, self.x_max_bins)
                    .map_err(FitError::InvalidInput)?,
            }),
        };

        let x_validation = split
            .as_ref()
            .map(|(_, validation_indices)| take_rows(x, validation_indices))
            .transpose()?;
        let validation_view = x_validation
            .as_ref()
            .or_else(|| external.map(|(vx, _)| vx))
            .map(|x_validation| {
                let training = &training_features;
                let dtypes = training
                    .column_names()
                    .into_iter()
                    .map(|name| {
                        (
                            name.to_string(),
                            training.column(name).unwrap().logical_dtype(),
                        )
                    })
                    .collect();
                NativeDataset::prediction(x_validation, &training_category_labels, &dtypes)
                    .map_err(FitError::InvalidInput)
            })
            .transpose()?;

        Ok(PreparedFlowFit {
            split: split.filter(|_| matches!(target.train, TrainingData::Projected(_))),
            training_features,
            validation_view,
            target,
            feature_category_labels: training_category_labels,
            histogram_strategy,
            resolved_seed,
        })
    }

    pub fn fit_frames(&mut self, x: &PTFrame, y: &PTFrame) -> Result<(), FitError> {
        self.fit_from_source(x, y, None)
    }

    /// Fit on training rows and score each attempted member layer on a separate holdout.
    pub fn fit_with_validation(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        x_val: &PTFrame,
        y_val: &PTFrame,
    ) -> Result<(), FitError> {
        self.fit_from_source(x, y, Some((x_val, y_val)))
    }

    fn fit_from_source(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        external: Option<(&PTFrame, &PTFrame)>,
    ) -> Result<(), FitError> {
        Self::validate_outcomes(y)?;
        if let Some((_, y_val)) = external {
            Self::validate_outcomes_for(y_val, "validation target")?;
        }
        self.n_jobs
            .clone()
            .install(FitError::InvalidInput, || self.fit_in_pool(x, y, external))
    }

    pub(super) fn validate_params(&self) -> Result<(), FitError> {
        if self.refit && self.early_stopping_rounds.is_none() {
            return Err(FitError::InvalidInput(
                "refit requires early_stopping_rounds".into(),
            ));
        }
        self.objective.validate().map_err(FitError::InvalidInput)?;
        if !self.min_gain.is_finite() || self.min_gain < 0.0 {
            return Err(FitError::InvalidInput(format!(
                "min_gain must be finite and non-negative; got {}",
                self.min_gain
            )));
        }
        if self.split_gain_mode != FlowSplitGainMode::Unconstrained
            && !matches!(self.objective, SplitObjective::Nll | SplitObjective::Mise)
        {
            return Err(FitError::InvalidInput(format!(
                "split_gain_mode is only supported for the 'nll' and 'mise' \
                 objectives; got {:?}. For other objectives the realized gain \
                 can reward splits that convey no information. Use 'nll' or \
                 'mise', or set split_gain_mode = 'unconstrained'.",
                self.objective
            )));
        }
        self.learning_rate
            .validate_for_flow(
                self.leaf_smoothing_lambda,
                self.leaf_density_floor,
                self.min_samples_xy,
            )
            .map_err(FitError::InvalidInput)?;
        validate_max_bins("x_max_bins", self.x_max_bins).map_err(FitError::InvalidInput)?;
        if self.n_rounds < 1 {
            return Err(FitError::InvalidInput(format!(
                "n_rounds must be at least 1; got {}",
                self.n_rounds
            )));
        }
        validate_sampling_fraction("row_subsampling_per_tree", self.row_subsampling_per_tree)?;
        validate_sampling_fraction("col_subsample_per_tree", self.col_subsample_per_tree)?;
        validate_sampling_fraction("col_subsample_per_node", self.col_subsample_per_node)?;
        if self.member_pair_budget == Some(0) {
            return Err(FitError::InvalidInput(
                "member_pair_budget must be at least 1 when set".to_string(),
            ));
        }
        if self.n_members == 0 {
            return Err(FitError::InvalidInput(
                "n_members must be at least 1".to_string(),
            ));
        }
        if self.n_exhaustive_members > self.n_members {
            return Err(FitError::InvalidInput(format!(
                "n_exhaustive_members must not exceed n_members; got {} and {}",
                self.n_exhaustive_members, self.n_members
            )));
        }
        Ok(())
    }

    fn fit_members(
        &self,
        prepared: &PreparedFlowFit,
        counts: Option<&[usize]>,
    ) -> Result<Vec<FlowMember>, FitError> {
        fit_all_members(self.n_members, |member_index| {
            let rounds = counts.map_or(self.n_rounds, |counts| counts[member_index]);
            let seed = member_seed(prepared.resolved_seed, member_index);
            let budget = self.pair_budget_for(member_index);
            match &prepared.target.train {
                TrainingData::Projected(train) => fit_projected_member(
                    self,
                    ProjectedMemberFitInputs {
                        target_policy: projected_policy(budget, seed),
                        training_features: &prepared.training_features,
                        initial_train: train,
                        source_rows: prepared.split.as_ref().map(|(rows, _)| rows.as_slice()),
                        validation: prepared.validation_inputs(),
                        x_strategy: prepared.histogram_strategy.as_ref(),
                        registry: Arc::new(DTypeRegistry::default()),
                        resolved_seed: seed,
                    },
                    rounds,
                ),
                TrainingData::Points(_) => {
                    let mut inputs = prepared.member_inputs(registry_for_member(budget, seed));
                    inputs.resolved_seed = seed;
                    fit_member(self, inputs, rounds)
                }
            }
        })
    }

    fn fit_in_pool(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        external: Option<(&PTFrame, &PTFrame)>,
    ) -> Result<(), FitError> {
        self.validate_params()?;
        let resolved_seed = self.resolved_fit_seed();
        let (y_name, mut prepared) = self.prepare_fit(x, y, resolved_seed, external)?;
        let mut members = self.fit_members(&prepared, None)?;
        if self.refit {
            let (counts, histories): (Vec<_>, Vec<_>) = members
                .into_iter()
                .map(|member| (member.n_layers(), member.validation_losses))
                .unzip();
            let dtype = prepared.target.base.logical_dtype();
            drop(prepared);
            let semantics = FieldSemantics::decode(y.batch().schema_ref().field(0))
                .map_err(FitError::InvalidInput)?;
            let mut rows = Observations::read(y, Some(dtype), "target", &semantics)?;
            let combined;
            let features = if let Some((vx, vy)) = external {
                rows = rows.append(Observations::read_validation(vy, dtype, semantics.support)?)?;
                let batch = arrow_select::concat::concat_batches(
                    x.batch().schema_ref(),
                    [x.batch(), vx.batch()],
                )
                .map_err(|e| {
                    FitError::InvalidInput(format!("cannot combine refit features: {e}"))
                })?;
                combined = PTFrame::from_batch(batch).map_err(FitError::InvalidInput)?;
                &combined
            } else {
                x
            };
            prepared =
                self.prepare_rows(features, rows, semantics.support, resolved_seed, None, None)?;
            members = self.fit_members(&prepared, Some(&counts))?;
            for (member, history) in members.iter_mut().zip(histories) {
                member.validation_losses = history;
            }
        }

        self.target_kind = Some(match &prepared.target.base {
            FlowOutcomeBase::Continuous(_) => FlowTargetKind::Continuous,
            FlowOutcomeBase::Quantized(base) => FlowTargetKind::QuantizedContinuous {
                resolution: base.resolution(),
                domain_idx: base.domain_indices(),
            },
        });
        self.base_cdf = Some(prepared.target.base);
        self.feature_category_labels = Some(prepared.feature_category_labels);
        self.members = members;
        self.y_col = Some(y_name);
        self.feature_schema = Some(
            prepared
                .training_features
                .columns()
                .into_iter()
                .map(|column| (column.name().to_owned(), column.logical_dtype()))
                .collect(),
        );
        Ok(())
    }
}

enum Observations {
    Points(Vec<f64>),
    Grid(Vec<f64>, crate::dataset_view::QuantizedContinuousSpec),
    Intervals(Vec<(f64, f64)>),
}

impl Observations {
    fn read_validation(
        v: &PTFrame,
        dtype: LogicalDType,
        support: Option<ContinuousSupport>,
    ) -> Result<Self, FitError> {
        let semantics = FieldSemantics::decode(v.batch().schema_ref().field(0))
            .map_err(FitError::InvalidInput)?;
        if semantics.support.is_some() && semantics.support != support {
            return Err(FitError::InvalidInput(format!(
                "validation target {:?}: conflicting support",
                v.batch().schema_ref().field(0).name()
            )));
        }
        Observations::read(
            v,
            Some(dtype),
            "validation target",
            &FieldSemantics {
                support,
                ..semantics
            },
        )
    }

    fn read(
        y: &PTFrame,
        required: Option<LogicalDType>,
        role: &str,
        semantics: &FieldSemantics,
    ) -> Result<Self, FitError> {
        if y.height() == 0 {
            return Err(FitError::InvalidInput(
                "target column must not be empty".into(),
            ));
        }
        let field = y.batch().schema_ref().field(0);
        let check = |bounds: ContinuousSupport, low, high, row| {
            bounds
                .check(low, high, row)
                .map_err(|e| FitError::InvalidInput(format!("{role} {:?}: {e}", field.name())))
        };
        if semantics.outcome_form() == OutcomeForm::ExplicitInterval {
            if required.is_some_and(|dtype| dtype != LogicalDType::Continuous) {
                return Err(FitError::InvalidInput(format!(
                    "{role} {:?}: explicit intervals require a continuous target without a grid",
                    field.name()
                )));
            }
            let intervals = read_intervals(y, semantics, role)?;
            if let Some(bounds) = semantics.support {
                for (row, &(low, high)) in intervals.iter().enumerate() {
                    check(bounds, low, high, row)?;
                }
            }
            return Ok(Self::Intervals(intervals));
        }
        let (dtype, values) = numeric_flow_outcomes(y, required)?;
        if let Some(bounds) = semantics.support {
            for (row, &v) in values.iter().enumerate() {
                check(bounds, v, v, row)?;
            }
        }
        Ok(match dtype {
            LogicalDType::Continuous => Self::Points(values),
            LogicalDType::QuantizedContinuous(spec) => Self::Grid(values, spec),
            _ => unreachable!("unsupported Flow target"),
        })
    }

    fn append(self, other: Self) -> Result<Self, FitError> {
        Ok(match (self, other) {
            (Self::Points(mut a), Self::Points(b)) => {
                a.extend(b);
                Self::Points(a)
            }
            (Self::Grid(mut a, spec), Self::Grid(b, _)) => {
                a.extend(b);
                Self::Grid(a, spec)
            }
            (Self::Intervals(mut a), Self::Intervals(b)) => {
                a.extend(b);
                Self::Intervals(a)
            }
            (Self::Intervals(mut a), Self::Points(b)) => {
                a.extend(b.into_iter().map(|v| (v, v)));
                Self::Intervals(a)
            }
            (Self::Points(a), Self::Intervals(b)) => {
                Self::Intervals(a.into_iter().map(|v| (v, v)).chain(b).collect())
            }
            _ => {
                return Err(FitError::InvalidInput(
                    "incompatible refit target domains".into(),
                ));
            }
        })
    }

    fn take(&self, indices: &[usize]) -> Self {
        match self {
            Self::Points(values) => Self::Points(indices.iter().map(|&i| values[i]).collect()),
            Self::Grid(values, spec) => {
                Self::Grid(indices.iter().map(|&i| values[i]).collect(), *spec)
            }
            Self::Intervals(values) => {
                Self::Intervals(indices.iter().map(|&i| values[i]).collect())
            }
        }
    }

    fn project(
        self,
        base: &FlowOutcomeBase,
        role: &str,
        indices: Option<&[usize]>,
    ) -> Result<TrainingData, FitError> {
        match (self, base) {
            (Self::Points(values), FlowOutcomeBase::Continuous(cdf)) => Ok(TrainingData::Points(
                values.into_iter().map(|v| cdf.forward(v)).collect(),
            )),
            (Self::Intervals(bounds), FlowOutcomeBase::Continuous(cdf)) => {
                let states = bounds
                    .into_iter()
                    .enumerate()
                    .map(|(i, b)| project_interval(cdf, b, indices.map_or(i, |idx| idx[i]), role))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(TrainingData::Projected(states))
            }
            (Self::Grid(values, _), FlowOutcomeBase::Quantized(grid)) => {
                let states = values
                    .into_iter()
                    .map(|value| grid.project(value).map_err(FitError::InvalidInput))
                    .collect::<Result<_, _>>()?;
                Ok(TrainingData::Projected(states))
            }
            _ => unreachable!("observation and base domains were checked at input"),
        }
    }

    fn validation(
        self,
        base: &FlowOutcomeBase,
        criterion: ValidationCriterion,
        indices: Option<&[usize]>,
    ) -> Result<ValidationData, FitError> {
        if criterion == ValidationCriterion::Nll {
            if let (Self::Points(values), FlowOutcomeBase::Continuous(cdf)) = (&self, base) {
                if values.iter().any(|&v| cdf.density(v) == 0.) {
                    return Err(FitError::InvalidInput(
                        "validation outcome outside the fitted Flow support".into(),
                    ));
                }
            }
            if let (Self::Grid(values, _), FlowOutcomeBase::Quantized(grid)) = (&self, base) {
                return values
                    .iter()
                    .map(|&v| grid.project(v).map_err(quantized_validation_error))
                    .collect::<Result<_, _>>()
                    .map(ValidationData::ProjectedNll);
            }
            return Ok(match self.project(base, "validation target", indices)? {
                TrainingData::Points(points) => ValidationData::PointNll(points),
                TrainingData::Projected(states) => ValidationData::ProjectedNll(states),
            });
        }
        let outcomes = match self {
            Self::Points(values) => values,
            Self::Intervals(bounds) => bounds
                .into_iter()
                .enumerate()
                .map(|(i, (left, right))| {
                    if left != right {
                        let row = indices.map_or(i, |idx| idx[i]);
                        return Err(FitError::InvalidInput(format!(
                            "validation target row {row}: unresolved intervals require validation_criterion='nll'"
                        )));
                    }
                    Ok(left)
                })
                .collect::<Result<_, _>>()?,
            Self::Grid(values, _) => {
                let FlowOutcomeBase::Quantized(grid) = base else {
                    unreachable!("grid validation requires a fitted grid")
                };
                values.into_iter().map(|value| {
                    let offset = grid.offset(value).map_err(quantized_validation_error)?;
                    grid.representative_at_offset(offset).map_err(FitError::InvalidInput)
                }).collect::<Result<_, _>>()?
            }
        };
        Ok(match criterion {
            ValidationCriterion::Mae => ValidationData::Mae(outcomes),
            ValidationCriterion::Crps => ValidationData::Crps(outcomes),
            ValidationCriterion::Nll => unreachable!(),
        })
    }
}

fn numeric_flow_outcomes(
    y: &PTFrame,
    required: Option<LogicalDType>,
) -> Result<(LogicalDType, Vec<f64>), FitError> {
    let name = y.batch().schema_ref().field(0).name();
    let overrides = required
        .into_iter()
        .map(|dtype| (name.clone(), dtype))
        .collect();
    let view = NativeDataset::prediction(y, &HashMap::new(), &overrides)
        .map_err(|error| FitError::InvalidInput(format!("Flow target: {error}")))?;
    let column = view.columns()[0];
    let dtype = column.logical_dtype();
    if !FlowPartitionTree::supports_target_domain(dtype) {
        return Err(FitError::InvalidInput(format!(
            "flow target logical dtype must be Continuous or QuantizedContinuous; got {dtype:?}"
        )));
    }
    let values = (0..column.len())
        .map(|row| {
            let value = column.get_f64(row).ok_or_else(|| {
                FitError::InvalidInput(format!(
                    "flow target outcomes must be non-null; found null at row {row}"
                ))
            })?;
            if !value.is_finite() {
                return Err(FitError::InvalidInput(format!(
                    "flow target outcomes must be finite; found {value} at row {row}"
                )));
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((dtype, values))
}

fn quantized_validation_error(error: String) -> FitError {
    if error == QUANTIZED_FLOW_OUTSIDE_FITTED_DOMAIN_ERROR {
        FitError::InvalidInput(
            "quantized Flow validation bin lies outside the shared fitted domain; increase boundaries_expansion_factor or provide a domain covering every supplied target"
                .to_string(),
        )
    } else {
        FitError::InvalidInput(error)
    }
}

fn registry_for_member(pair_budget: Option<usize>, seed: Option<u64>) -> Arc<DTypeRegistry> {
    let mut registry = DTypeRegistry::default();
    let plugin = match pair_budget {
        Some(max_pairs) => {
            ContinuousPlugin::with_target_candidate_generator(Arc::new(PairMidpointCandidates {
                seed: seed.expect("random pairs require a resolved fit seed"),
                max_pairs,
            }))
        }
        None => ContinuousPlugin::new(),
    };
    registry.register(Box::new(plugin));
    Arc::new(registry)
}

fn validate_prediction_outcomes(
    x: &PTFrame,
    outcomes: &[f64],
    operation: &str,
) -> Result<(), PredictError> {
    if x.height() != outcomes.len() {
        return Err(PredictError::InvalidInput(format!(
            "{operation} requires one outcome per query row; got {} rows and {} outcomes",
            x.height(),
            outcomes.len()
        )));
    }
    if let Some((row, value)) = outcomes
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(PredictError::InvalidInput(format!(
            "{operation} outcomes must be finite; found {value} at row {row}"
        )));
    }
    Ok(())
}

fn contextualize_member_error(member_index: usize, error: FitError) -> FitError {
    match error {
        error @ FitError::UnsupportedOutcome { .. } => error,
        FitError::InvalidInput(message) => {
            FitError::InvalidInput(format!("flow member {member_index}: {message}"))
        }
        FitError::Numerical(message) => {
            FitError::Numerical(format!("flow member {member_index}: {message}"))
        }
    }
}

fn fit_all_members<F>(n_members: usize, fit_one: F) -> Result<Vec<FlowMember>, FitError>
where
    F: Fn(usize) -> Result<FlowMember, FitError> + Sync,
{
    // Reserve before parallel fitting so impossible member counts fail cleanly.
    let mut members = Vec::new();
    members.try_reserve_exact(n_members).map_err(|error| {
        FitError::InvalidInput(format!(
            "could not allocate {n_members} flow members: {error}"
        ))
    })?;
    if n_members == 1 {
        return fit_one(0)
            .map(|member| vec![member])
            .map_err(|error| contextualize_member_error(0, error));
    }
    (0..n_members)
        .into_par_iter()
        .map(|index| fit_one(index).map_err(|error| contextualize_member_error(index, error)))
        .collect_into_vec(&mut members);
    members.into_iter().collect()
}

impl FlowPartitionTree {
    fn base(&self) -> Result<&FlowOutcomeBase, PredictError> {
        let base = self.base_cdf.as_ref().ok_or(PredictError::NotFitted)?;
        if self.members.is_empty() {
            return Err(PredictError::NotFitted);
        }
        Ok(base)
    }

    fn continuous_base(&self) -> Result<&BaseCdf, PredictError> {
        match self.base()? {
            FlowOutcomeBase::Continuous(base) => Ok(base),
            FlowOutcomeBase::Quantized(_) => Err(PredictError::InvalidInput(
                "continuous Flow prediction exporters are unavailable for quantized targets"
                    .to_string(),
            )),
        }
    }

    fn quantized_base(&self) -> Result<&QuantizedFlowBase, PredictError> {
        match self.base()? {
            FlowOutcomeBase::Quantized(base) => Ok(base),
            FlowOutcomeBase::Continuous(_) => Err(PredictError::InvalidInput(
                "quantized Flow predictions are unavailable for continuous targets".to_string(),
            )),
        }
    }

    fn prediction_features(&self, x: &PTFrame) -> Result<NativeDataset, PredictError> {
        let schema = self
            .feature_schema
            .as_ref()
            .ok_or(PredictError::NotFitted)?;
        if x.width() != schema.len()
            || schema
                .iter()
                .any(|(name, _)| x.batch().schema_ref().index_of(name).is_err())
        {
            return Err(PredictError::InvalidInput(
                "query features do not match the fitted Flow feature columns".into(),
            ));
        }
        let labels = self
            .feature_category_labels
            .as_ref()
            .ok_or(PredictError::NotFitted)?;
        let dtypes = schema.iter().cloned().collect();
        NativeDataset::prediction(x, labels, &dtypes).map_err(PredictError::InvalidInput)
    }

    fn ensemble_terminal_maps(&self, x: &PTFrame) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        self.base()?;
        let features = self.prediction_features(x)?;
        predict::ensemble_terminal_maps(&self.members, &features)
    }

    /// Paired original-scale density, with atom probability divided by bin width for quantized outcomes.
    pub fn predict_density(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            let base = self.base()?;
            let target = self.y_col.as_deref().ok_or(PredictError::NotFitted)?;
            crate::predict::conditional::query_outcomes(
                target,
                base.logical_dtype(),
                y,
                x.height(),
                true,
                |values| {
                    let features = self.prediction_features(x)?;
                    match base {
                        FlowOutcomeBase::Continuous(base) => predict::paired_continuous_density(
                            base,
                            &self.members,
                            &features,
                            values,
                        ),
                        FlowOutcomeBase::Quantized(base) => predict::paired_quantized_density(
                            base,
                            &self.members,
                            &features,
                            values,
                        ),
                    }
                },
            )
        })
    }

    /// Sparse conditional distributions over a fitted quantized lattice.
    pub fn predict_quantized_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<QuantizedRunDistribution>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_quantized_proba_in_pool(x)
        })
    }

    fn predict_quantized_proba_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<QuantizedRunDistribution>, PredictError> {
        let base = self.quantized_base()?;
        let y_col = self.y_col.as_ref().ok_or(PredictError::NotFitted)?;
        let target_name = target_name(&y_col);
        self.ensemble_terminal_maps(x)?
            .iter()
            .map(|map| quantized_predict::run_distribution_from_map(base, map, &target_name))
            .collect()
    }

    /// Packed sparse conditional distributions over a fitted Uniform quantized lattice.
    pub fn predict_quantized_proba_batch(
        &self,
        x: &PTFrame,
    ) -> Result<QuantizedRunBatch, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_quantized_proba_batch_in_pool(x)
        })
    }

    fn predict_quantized_proba_batch_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<QuantizedRunBatch, PredictError> {
        let base = self.quantized_base()?;
        let rows = self.predict_quantized_proba_in_pool(x)?;
        QuantizedRunBatch::from_rows(base.resolution(), base.domain_indices(), rows)
    }

    #[cfg(test)]
    fn ensemble_terminal_maps_reference(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        self.base()?;
        let features = self.prediction_features(x)?;
        let member_maps = self
            .members
            .iter()
            .map(|member| member.terminal_maps_reference(&features))
            .collect::<Result<Vec<_>, _>>()?;
        let weights = vec![1.0 / self.members.len() as f64; self.members.len()];
        (0..x.height())
            .map(|row| {
                let maps = member_maps
                    .iter()
                    .map(|rows| &rows[row])
                    .collect::<Vec<_>>();
                PiecewiseLinearMap::convex_combination(&maps, &weights)
                    .map_err(PredictError::Numerical)
            })
            .collect()
    }

    /// Composed interval probabilities at representable endpoints in outcome space.
    fn predict_physical_mass_segments(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<(f64, f64, f64)>>, PredictError> {
        let base = self.continuous_base()?;
        let terminal_maps = self.ensemble_terminal_maps(x)?;

        let mut out = Vec::with_capacity(terminal_maps.len());
        let support_low = base.inverse(0.0);
        for composed in terminal_maps {
            let mut knots = composed.knots_x.clone();
            knots.extend(base.u_knots());
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            let interval_count = knots.len() - 1;
            // Physical endpoints round to f64. Evaluate the CDF at those
            // exported endpoints before differencing, including when several coincide.
            let mut low = support_low;
            let mut previous = 0.0;
            let intervals = knots.into_iter().skip(1).flat_map(|u| {
                let high = base.inverse(u);
                let cdf = if u == 1.0 {
                    1.0
                } else {
                    composed.eval(base.probability(high))
                };
                let left = (high - low).is_infinite().then(|| {
                    let zero_cdf = composed.eval(base.probability(0.0));
                    let left = (low, 0.0, zero_cdf - previous);
                    low = 0.0;
                    previous = zero_cdf;
                    left
                });
                let interval = (low, high, cdf - previous);
                low = high;
                previous = cdf;
                left.into_iter().chain([interval])
            });
            out.push(finite_physical_mass_segments(intervals, interval_count)?);
        }
        Ok(out)
    }

    /// Density view retained for exact-density tests and transformed bases.
    #[cfg(test)]
    fn predict_unit_density_segments(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<(f64, f64, f64)>>, PredictError> {
        let base = self.continuous_base()?;
        let terminal_maps = self.ensemble_terminal_maps(x)?;

        let mut out = Vec::with_capacity(terminal_maps.len());
        for composed in terminal_maps {
            let mut knots = composed.knots_x.clone();
            knots.extend(base.u_knots());
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            let segments = knots
                .windows(2)
                .filter_map(|window| {
                    let (low, high) = (window[0], window[1]);
                    // Exact-knot lookup selects the interval to the right, so
                    // probing `low` returns the slope on `(low, high]` even
                    // when adjacent floats have no representable midpoint.
                    (high > low).then(|| (low, high, composed.slope(low)))
                })
                .collect();
            out.push(segments);
        }
        Ok(out)
    }

    /// Reference knot-pullback implementation retained as a test oracle.
    #[cfg(test)]
    fn predict_unit_density_segments_reference(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<(f64, f64, f64)>>, PredictError> {
        let base = self.continuous_base()?;
        let [member] = self.members.as_slice() else {
            return Err(PredictError::InvalidInput(
                "single-stack density reference requires exactly one member".to_string(),
            ));
        };
        let features = self.prediction_features(x)?;
        let maps_by_layer = member
            .layers
            .iter()
            .map(|layer| layer.damped_maps(&features))
            .collect::<Result<Vec<_>, _>>()?;
        let n = x.height();

        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let layer_maps: Vec<&crate::flow::transport::PiecewiseLinearMap> =
                maps_by_layer.iter().map(|ms| &ms[row]).collect();

            // Materialize the composed knot set in u-space by pulling each layer's
            // input knots back through the earlier composed map (flow:lem:composed).
            let mut composed_knots: Vec<f64> = vec![0.0, 1.0];
            // Seed with the base density's u-space breakpoints. These already live
            // in u^(0)-space (the base CDF is applied before layer 1), so they need
            // no pullback. Including them ensures every composed segment lies within
            // a single base-CDF linear piece, making ρ exactly constant per segment.
            composed_knots.extend(base.u_knots());
            // Composed map so far (identity at t=0).
            for (t, m) in layer_maps.iter().enumerate() {
                // Pull this layer's knots back through layers [0, t).
                for &k in m.interior_knots() {
                    let mut u = k;
                    for earlier in layer_maps[..t].iter().rev() {
                        u = earlier.invert(u);
                    }
                    composed_knots.push(u);
                }
            }
            composed_knots.sort_by(|a, b| a.partial_cmp(b).unwrap());
            composed_knots.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

            // Within each pulled-back interval the product of layer slopes is
            // constant. Keep the exact model density in base-CDF space.
            let mut segments = Vec::with_capacity(composed_knots.len().saturating_sub(1));
            for w in composed_knots.windows(2) {
                let (u0, u1) = (w[0], w[1]);
                if u1 <= u0 {
                    continue;
                }
                let umid = 0.5 * (u0 + u1);
                // Trajectory + product of layer slopes (density in u-space).
                let mut u = umid;
                let mut dens_u = 1.0;
                for m in &layer_maps {
                    dens_u *= m.slope(u);
                    u = m.eval(u);
                }
                segments.push((u0, u1, dens_u));
            }
            out.push(segments);
        }
        Ok(out)
    }

    /// Composed piecewise-constant conditional PDF over y, one per query row.
    pub fn predict_density_grid(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_density_grid_in_pool(x)
        })
    }

    fn predict_density_grid_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        let y_col = self.y_col.clone().ok_or(PredictError::NotFitted)?;
        let target_name = target_name(&y_col);
        let row_segments = self.predict_physical_mass_segments(x)?;

        let mut out = Vec::with_capacity(row_segments.len());
        for physical_segments in row_segments {
            let mut cells = Vec::with_capacity(physical_segments.len());
            for (y0, y1, mass) in physical_segments {
                let rule: Box<dyn DynRule> =
                    Box::new(ContinuousInterval::new(y0, y1, true, true, None, true));
                let mut target_rules: HashMap<String, Box<dyn DynRule>> = HashMap::new();
                target_rules.insert(target_name.clone(), rule);
                cells.push(ConditionedCell { target_rules, mass });
            }
            out.push(PiecewiseConstantDistribution::from_cells(cells));
        }
        Ok(out)
    }

    /// Conditional CDF `F̂_Y(y_i | x_i)` = composed transport of `F(y_i)`.
    pub fn predict_cdf(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_cdf_in_pool(x, y)
        })
    }

    fn predict_cdf_in_pool(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        let base = self.base()?;
        validate_prediction_outcomes(x, y, "predict_cdf")?;
        match base {
            FlowOutcomeBase::Continuous(base) => {
                let initial_values = y
                    .iter()
                    .map(|&outcome| base.probability(outcome))
                    .collect::<Vec<_>>();
                let features = self.prediction_features(x)?;
                predict::ensemble_transport_values(&self.members, &features, &initial_values)
            }
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .zip(y)
                .map(|(distribution, &outcome)| {
                    distribution
                        .quantized_cdf(outcome)
                        .map_err(PredictError::Numerical)
                })
                .collect(),
        }
    }

    /// Probability mass for paired outcomes; zero for a continuous fitted law.
    pub fn predict_pmf(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_pmf_in_pool(x, y)
        })
    }

    fn predict_pmf_in_pool(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        let base = self.base()?;
        validate_prediction_outcomes(x, y, "predict_pmf")?;
        match base {
            FlowOutcomeBase::Continuous(_) => {
                let maps = self.ensemble_terminal_maps(x)?;
                Ok(vec![0.0; maps.len()])
            }
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .zip(y)
                .map(|(distribution, &outcome)| {
                    distribution
                        .quantized_mass(outcome)
                        .map_err(PredictError::Numerical)
                })
                .collect(),
        }
    }

    /// Density for paired outcomes; quantized mass is divided by resolution.
    pub fn predict_pdf(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_pdf_in_pool(x, y)
        })
    }

    fn predict_pdf_in_pool(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        let base = self.base()?;
        validate_prediction_outcomes(x, y, "predict_pdf")?;
        match base {
            FlowOutcomeBase::Continuous(base) => {
                predict::continuous_densities(base, &self.ensemble_terminal_maps(x)?, y)
            }
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .zip(y)
                .map(|(distribution, &outcome)| {
                    distribution
                        .quantized_pdf(outcome)
                        .map_err(PredictError::Numerical)
                })
                .collect(),
        }
    }

    /// Log density for continuous fits and log probability mass for quantized fits.
    pub fn predict_log_prob(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_log_prob_in_pool(x, y)
        })
    }

    fn predict_log_prob_in_pool(&self, x: &PTFrame, y: &[f64]) -> Result<Vec<f64>, PredictError> {
        let base = self.base()?;
        validate_prediction_outcomes(x, y, "predict_log_prob")?;
        match base {
            FlowOutcomeBase::Continuous(base) => {
                Ok(
                    predict::continuous_densities(base, &self.ensemble_terminal_maps(x)?, y)?
                        .into_iter()
                        .map(f64::ln)
                        .collect(),
                )
            }
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .zip(y)
                .map(|(distribution, &outcome)| {
                    distribution
                        .quantized_mass(outcome)
                        .map(f64::ln)
                        .map_err(PredictError::Numerical)
                })
                .collect(),
        }
    }

    /// One conditional quantile probability per query row.
    pub fn predict_quantile_pairs(
        &self,
        x: &PTFrame,
        alphas: &[f64],
    ) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_quantile_pairs_in_pool(x, alphas)
        })
    }

    fn predict_quantile_pairs_in_pool(
        &self,
        x: &PTFrame,
        alphas: &[f64],
    ) -> Result<Vec<f64>, PredictError> {
        if x.height() != alphas.len() {
            return Err(PredictError::InvalidInput(format!(
                "predict_quantile_pairs requires one probability per query row; got {} rows and {} probabilities",
                x.height(),
                alphas.len()
            )));
        }
        if let Some((row, probability)) = alphas
            .iter()
            .copied()
            .enumerate()
            .find(|(_, probability)| !probability.is_finite())
        {
            return Err(PredictError::InvalidInput(format!(
                "quantile probabilities must be finite; found {probability} at row {row}"
            )));
        }
        match self.base()? {
            FlowOutcomeBase::Continuous(base) => Ok(self
                .ensemble_terminal_maps(x)?
                .into_iter()
                .zip(alphas)
                .map(|(map, &alpha)| base.inverse(map.invert(alpha.clamp(0.0, 1.0))))
                .collect()),
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .zip(alphas)
                .map(|(distribution, &alpha)| {
                    distribution
                        .quantized_quantile(alpha)
                        .map_err(PredictError::Numerical)
                })
                .collect(),
        }
    }

    /// Conditional quantiles: invert the averaged terminal map then F^{-1}.
    pub fn predict_quantiles(
        &self,
        x: &PTFrame,
        alphas: &[f64],
    ) -> Result<Vec<Vec<f64>>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_quantiles_in_pool(x, alphas)
        })
    }

    fn predict_quantiles_in_pool(
        &self,
        x: &PTFrame,
        alphas: &[f64],
    ) -> Result<Vec<Vec<f64>>, PredictError> {
        let base = self.base()?;
        if let Some((index, probability)) = alphas
            .iter()
            .copied()
            .enumerate()
            .find(|(_, probability)| !probability.is_finite())
        {
            return Err(PredictError::InvalidInput(format!(
                "quantile probabilities must be finite; found {probability} at index {index}"
            )));
        }
        match base {
            FlowOutcomeBase::Continuous(base) => Ok(self
                .ensemble_terminal_maps(x)?
                .into_iter()
                .map(|map| {
                    alphas
                        .iter()
                        .map(|&alpha| base.inverse(map.invert(alpha.clamp(0.0, 1.0))))
                        .collect()
                })
                .collect()),
            FlowOutcomeBase::Quantized(_) => self
                .predict_quantized_proba(x)?
                .iter()
                .map(|distribution| {
                    alphas
                        .iter()
                        .map(|&alpha| {
                            distribution
                                .quantized_quantile(alpha)
                                .map_err(PredictError::Numerical)
                        })
                        .collect()
                })
                .collect(),
        }
    }
}

impl FlowPartitionTree {
    pub fn fit(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        sample_weights: Option<&[f64]>,
    ) -> Result<Self, FitError> {
        if sample_weights.is_some() {
            return Err(FitError::InvalidInput(
                "Flow does not support sample weights".into(),
            ));
        }
        self.fit_frames(x, y)?;
        Ok(self.clone())
    }

    pub fn predict(&self, x: &PTFrame) -> Result<PTFrame, PredictError> {
        let y_col = self.y_col.clone().ok_or(PredictError::NotFitted)?;
        let means = match self.base()? {
            FlowOutcomeBase::Continuous(base) => {
                let features = self.prediction_features(x)?;
                predict::ensemble_means(&self.members, &features, base)?
            }
            FlowOutcomeBase::Quantized(base) => {
                self.n_jobs.install(PredictError::InvalidInput, || {
                    let features = self.prediction_features(x)?;
                    predict::ensemble_quantized_means(&self.members, &features, base)
                })?
            }
        };
        PTFrame::from_columns([(
            original_target_name(&y_col),
            Arc::new(Float64Array::from(means)) as ArrayRef,
        )])
        .map_err(|error| PredictError::Numerical(error.to_string()))
    }
}

/// Merge physical intervals whose positive density cannot be represented as a finite `f64`.
///
/// A deep transport can assign finite mass to a subnormal-width unit interval.
/// The corresponding density is not representable, and a bounded base CDF can
/// also map several such intervals to the same physical endpoint. Merge only
/// those numerically unrepresentable intervals with an adjacent interval while
/// retaining their total probability mass.
fn finite_physical_mass_segments(
    intervals: impl Iterator<Item = (f64, f64, f64)>,
    interval_count: usize,
) -> Result<Vec<(f64, f64, f64)>, PredictError> {
    let mut physical = Vec::<(f64, f64, f64)>::with_capacity(interval_count);
    let mut pending_low = None;
    let mut pending_high = 0.0;
    let mut pending_mass = 0.0;

    for (low, high, mass) in intervals {
        if !mass.is_finite() || mass < 0.0 {
            return Err(PredictError::Numerical(format!(
                "flow CDF produced invalid interval mass {mass} on ({low}, {high}]"
            )));
        }
        if !low.is_finite() || !high.is_finite() || high < low {
            return Err(PredictError::Numerical(format!(
                "flow base inverse produced invalid interval ({low}, {high}]"
            )));
        }

        if pending_low.is_none() {
            if mass == 0.0 {
                continue;
            }
            pending_low = Some(low);
        }
        pending_high = high;
        pending_mass += mass;
        if !pending_mass.is_finite() {
            return Err(PredictError::Numerical(
                "flow interval masses overflowed while constructing a prediction".to_string(),
            ));
        }

        let start = pending_low.unwrap();
        let width = pending_high - start;
        if width > 0.0 && (pending_mass / width).is_finite() {
            physical.push((start, pending_high, pending_mass));
            pending_low = None;
            pending_mass = 0.0;
        }
    }

    if let Some(start) = pending_low {
        let Some(last) = physical.last_mut() else {
            return Err(PredictError::Numerical(format!(
                "flow prediction mass is concentrated on an unrepresentable physical interval ({start}, {pending_high}]"
            )));
        };
        last.1 = last.1.max(pending_high);
        last.2 += pending_mass;
        let width = last.1 - last.0;
        if !last.2.is_finite() || width <= 0.0 || !(last.2 / width).is_finite() {
            return Err(PredictError::Numerical(
                "flow prediction could not merge an unrepresentable terminal interval".to_string(),
            ));
        }
    }

    if physical.is_empty() {
        return Err(PredictError::Numerical(
            "flow prediction produced no positive physical interval mass".to_string(),
        ));
    }
    Ok(physical)
}

fn holdout_indices(
    n_rows: usize,
    n_validation: usize,
    seed: Option<u64>,
) -> (Vec<usize>, Vec<usize>) {
    let mut indices: Vec<usize> = (0..n_rows).collect();
    let mut rng = StdRng::seed_from_u64(seed.unwrap_or(0));
    indices.shuffle(&mut rng);
    let validation = indices[..n_validation].to_vec();
    let training = indices[n_validation..].to_vec();
    (training, validation)
}

fn take_rows(frame: &PTFrame, indices: &[usize]) -> Result<PTFrame, FitError> {
    frame.take(indices).map_err(FitError::InvalidInput)
}

#[cfg(test)]
mod tests {
    use crate::PredictDistribution;
    use crate::flow::test_frame::floats;
    use arrow_array::cast::AsArray;

    use super::super::flow_target_name;
    use super::*;
    use crate::cell::Cell;
    use crate::dataset_view::{DatasetView, QuantizedContinuousSpec};
    use crate::flow::layer::FlowLayer;
    use crate::loss::{CellStats, SplitObjective};
    use crate::rule::{DynRule, DynValue};
    use crate::split_result::SplitKind;
    use crate::tree::{FittedNode, Tree};
    use crate::x_split::XSplitBackend;

    const DENSITY_EQUIVALENCE_ABSOLUTE_TOLERANCE: f64 = 1e-10;
    // The optimized path recovers slopes from composed-map ordinates, whereas
    // the reference multiplies layer slopes. Deep stacks and narrow intervals
    // amplify their harmless difference in floating-point evaluation order.
    const DENSITY_EQUIVALENCE_RELATIVE_TOLERANCE: f64 = 1e-10;

    #[test]
    fn continuous_flow_root_needs_no_target_reads() {
        use crate::dataset_view::ColumnView;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct CountingTarget {
            reads: AtomicUsize,
        }

        impl ColumnView for CountingTarget {
            fn support(&self) -> Option<ContinuousSupport> {
                Some(ContinuousSupport::UNIT)
            }

            fn name(&self) -> &str {
                flow_target_name()
            }

            fn len(&self) -> usize {
                100
            }

            fn logical_dtype(&self) -> LogicalDType {
                LogicalDType::Continuous
            }

            fn get_f64(&self, idx: usize) -> Option<f64> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                Some(if idx % 2 == 0 { 0.25 } else { 0.75 })
            }

            fn get_cat(&self, _: usize) -> Option<usize> {
                None
            }

            fn get_i64(&self, _: usize) -> Option<i64> {
                None
            }

            fn is_null(&self, _: usize) -> bool {
                false
            }
        }

        for budget in [None, Some(4)] {
            let registry = registry_for_member(budget, Some(17));
            let plugin = registry.get_or_panic(LogicalDType::Continuous);
            let column = CountingTarget::default();
            let _rule = plugin.default_rule(&column, 0.0);
            assert_eq!(column.reads.load(Ordering::Relaxed), 0, "budget={budget:?}");
        }
    }

    fn quantized_override(resolution: f64) -> HashMap<String, LogicalDType> {
        HashMap::from([(
            "y".to_string(),
            LogicalDType::quantized_continuous(resolution).unwrap(),
        )])
    }

    #[test]
    fn validation_criterion_default_and_wire_order_are_stable() {
        assert_eq!(ValidationCriterion::default(), ValidationCriterion::Nll);
        assert_eq!(ValidationCriterion::Nll.as_str(), "nll");
        assert_eq!(ValidationCriterion::Crps.as_str(), "crps");
        assert_eq!(ValidationCriterion::Mae.as_str(), "mae");
        assert_eq!(
            bincode::serialize(&ValidationCriterion::Nll).unwrap(),
            0_u32.to_le_bytes()
        );
        assert_eq!(
            bincode::serialize(&ValidationCriterion::Crps).unwrap(),
            1_u32.to_le_bytes()
        );
        assert_eq!(
            bincode::serialize(&ValidationCriterion::Mae).unwrap(),
            2_u32.to_le_bytes()
        );
        assert_eq!(
            FlowPartitionTree::default().validation_criterion,
            ValidationCriterion::Nll
        );
    }

    #[test]
    fn flow_objective_defaults_to_nll() {
        assert_eq!(FlowPartitionTree::default().objective, SplitObjective::Nll);
    }

    #[test]
    fn flow_leaf_density_floor_defaults_to_zero() {
        assert_eq!(FlowPartitionTree::default().leaf_density_floor, 0.0);
    }

    #[test]
    fn split_gain_mode_defaults_to_unconstrained_and_roundtrips() {
        assert_eq!(
            FlowPartitionTree::default().split_gain_mode,
            FlowSplitGainMode::Unconstrained
        );
        for mode in [
            FlowSplitGainMode::Unconstrained,
            FlowSplitGainMode::SmoothingAware,
            FlowSplitGainMode::LearningRateAware,
            FlowSplitGainMode::Realized,
        ] {
            let configured = FlowPartitionTree {
                split_gain_mode: mode,
                ..Default::default()
            };
            let restored: FlowPartitionTree =
                serde_json::from_value(serde_json::to_value(&configured).unwrap()).unwrap();
            assert_eq!(restored.split_gain_mode, mode);
            let binary: FlowPartitionTree =
                bincode::deserialize(&bincode::serialize(&configured).unwrap()).unwrap();
            assert_eq!(binary.split_gain_mode, mode);
        }
    }

    #[test]
    fn flow_fit_rejects_nonfinite_or_negative_min_gain() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
        let y = PTFrame::from_columns([("y", floats([0.0, 0.25, 0.75, 1.0]))]).unwrap();
        for min_gain in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = FlowPartitionTree {
                n_rounds: 1,
                n_members: 1,
                min_gain,
                ..Default::default()
            }
            .fit_frames(&x, &y)
            .unwrap_err();
            let FitError::InvalidInput(message) = error else {
                panic!("expected InvalidInput for min_gain={min_gain}, got {error:?}")
            };
            assert!(message.contains("min_gain"), "{message}");
            assert!(message.contains("finite and non-negative"), "{message}");
        }
    }

    #[test]
    fn active_split_gain_modes_use_a_strictly_positive_internal_threshold() {
        for (mode, lambda, eta, active) in [
            (FlowSplitGainMode::Unconstrained, 2.0, 0.3, false),
            (FlowSplitGainMode::SmoothingAware, 0.0, 0.3, false),
            (FlowSplitGainMode::SmoothingAware, 2.0, 1.0, true),
            (FlowSplitGainMode::LearningRateAware, 2.0, 1.0, false),
            (FlowSplitGainMode::LearningRateAware, 0.0, 0.3, true),
            (FlowSplitGainMode::Realized, 0.0, 1.0, false),
            (FlowSplitGainMode::Realized, 2.0, 1.0, true),
            (FlowSplitGainMode::Realized, 0.0, 0.3, true),
        ] {
            let estimator = FlowPartitionTree {
                split_gain_mode: mode,
                leaf_smoothing_lambda: lambda,
                min_gain: 0.0,
                ..Default::default()
            };
            assert_eq!(
                estimator
                    .layer_builder_config(Some(7), 0, eta)
                    .restrictions
                    .min_gain,
                if active { f64::from_bits(1) } else { 0.0 },
            );
        }
    }

    fn fit_split_gain_ranking_fixture(
        leaf_smoothing_lambda: f64,
        eta: f64,
        split_gain_mode: FlowSplitGainMode,
    ) -> FlowPartitionTree {
        let x = PTFrame::from_columns([("x", floats(vec![0.0; 15]))]).unwrap();
        let mut outcomes = vec![0.0];
        outcomes.extend(vec![0.5; 7]);
        outcomes.extend(vec![1.0; 7]);
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            n_members: 1,
            base_cdf_kind: BaseCdfKind::Affine,
            boundaries_expansion_factor: 0.0,
            max_depth: 1,
            max_leaves: 2,
            learning_rate: eta.into(),
            leaf_smoothing_lambda,
            split_gain_mode,
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            min_samples_xy: 1.0,
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    }

    #[test]
    fn smoothing_aware_mode_reorders_target_cuts_and_is_inactive_at_zero_lambda() {
        let ordinary = fit_split_gain_ranking_fixture(10.0, 1.0, FlowSplitGainMode::Unconstrained);
        let smoothed = fit_split_gain_ranking_fixture(10.0, 1.0, FlowSplitGainMode::SmoothingAware);
        let (_, ordinary_cut) = flow_root_split(&ordinary);
        let (_, smoothed_cut) = flow_root_split(&smoothed);
        assert!((ordinary_cut - 0.25).abs() < 1e-12, "{ordinary_cut}");
        assert!((smoothed_cut - 0.75).abs() < 1e-12, "{smoothed_cut}");

        let realized = fit_split_gain_ranking_fixture(10.0, 0.3, FlowSplitGainMode::Realized);
        assert!(!realized.members[0].layers[0].tree.split_history.is_empty());

        for (mode, lambda, eta) in [
            (FlowSplitGainMode::SmoothingAware, 0.0, 0.3),
            (FlowSplitGainMode::LearningRateAware, 0.0, 1.0),
            (FlowSplitGainMode::Realized, 0.0, 1.0),
        ] {
            let baseline =
                fit_split_gain_ranking_fixture(lambda, eta, FlowSplitGainMode::Unconstrained);
            let aware = fit_split_gain_ranking_fixture(lambda, eta, mode);
            assert_eq!(
                canonical_json_bytes(&baseline.members[0].layers[0].tree),
                canonical_json_bytes(&aware.members[0].layers[0].tree),
            );
        }
    }

    #[test]
    fn learning_rate_aware_mode_reorders_target_cuts() {
        let ordinary = fit_split_gain_ranking_fixture(0.0, 0.3, FlowSplitGainMode::Unconstrained);
        let aware = fit_split_gain_ranking_fixture(0.0, 0.3, FlowSplitGainMode::LearningRateAware);
        assert!((flow_root_split(&ordinary).1 - 0.25).abs() < 1e-12);
        assert!((flow_root_split(&aware).1 - 0.75).abs() < 1e-12);
    }

    #[test]
    fn split_gain_modes_reject_objectives_without_supported_stationary_points() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))])
            .unwrap();
        let y = PTFrame::from_columns([("y", floats([0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.3, 0.7]))])
            .unwrap();
        for mode in [
            FlowSplitGainMode::SmoothingAware,
            FlowSplitGainMode::LearningRateAware,
            FlowSplitGainMode::Realized,
        ] {
            for objective in [
                SplitObjective::Hellinger,
                SplitObjective::JensenShannon,
                SplitObjective::SkewKl { weight: 0.1 },
            ] {
                let error = FlowPartitionTree {
                    objective,
                    split_gain_mode: mode,
                    ..Default::default()
                }
                .fit_frames(&x, &y)
                .unwrap_err();
                let FitError::InvalidInput(message) = error else {
                    panic!("expected InvalidInput for {objective:?}, got {error:?}")
                };
                assert!(message.contains("split_gain_mode"), "{message}");
                assert!(message.contains("nll"), "{message}");
                assert!(message.contains("mise"), "{message}");
            }
        }
    }

    #[test]
    fn smoothing_aware_mode_histogram_x_split_records_adapter_gain() {
        let (x, y) = toy_data(150);
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            n_members: 1,
            max_depth: 3,
            max_leaves: 8,
            x_split_backend: XSplitBackend::Histogram,
            x_max_bins: 8,
            leaf_smoothing_lambda: 10.0,
            split_gain_mode: FlowSplitGainMode::SmoothingAware,
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();

        let tree = &estimator.members[0].layers[0].tree;
        let split = tree
            .split_history
            .iter()
            .find(|split| split.split_kind == SplitKind::XSplit)
            .expect("fixture must produce a histogram X split");
        let stats = |node: &FittedNode| {
            CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume())
        };
        let layer = &estimator.members[0].layers[0];
        let expected = estimator.layer_loss(layer.eta).gain(
            &stats(&tree.nodes[split.parent_index]),
            &stats(&tree.nodes[split.left_child_index]),
            &stats(&tree.nodes[split.right_child_index]),
            crate::ReferenceMeasure::Geometric.context(x.height() as f64),
        );
        assert!((split.gain - expected).abs() < 1e-12);
    }

    #[test]
    fn every_round_scores_splits_with_its_resolved_learning_rate() {
        let (x, y) = toy_data(150);
        let mut estimator = FlowPartitionTree {
            n_rounds: 2,
            n_members: 1,
            learning_rate: LearningRateSchedule::Cosine {
                initial: 1.0,
                final_rate: 0.3,
            },
            split_gain_mode: FlowSplitGainMode::LearningRateAware,
            max_depth: 3,
            max_leaves: 8,
            seed: Some(17),
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            min_samples_xy: 1.0,
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        let layers = &estimator.members[0].layers;
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].eta, 1.0);
        assert_eq!(layers[1].eta, 0.3);
        for layer in layers {
            let split = layer
                .tree
                .split_history
                .first()
                .expect("fixture must split");
            let stats = |index: usize| {
                let node = &layer.tree.nodes[index];
                CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume())
            };
            let expected = estimator.layer_loss(layer.eta).gain(
                &stats(split.parent_index),
                &stats(split.left_child_index),
                &stats(split.right_child_index),
                crate::ReferenceMeasure::Geometric.context(x.height() as f64),
            );
            assert!((split.gain - expected).abs() <= 1e-12);
        }
    }

    #[test]
    fn realized_split_gain_produces_finite_splits_and_normalized_predictions() {
        let (x, y) = toy_data(150);
        let mut estimator = FlowPartitionTree {
            n_rounds: 2,
            n_members: 1,
            learning_rate: 0.3.into(),
            leaf_smoothing_lambda: 2.0,
            split_gain_mode: FlowSplitGainMode::Realized,
            max_depth: 3,
            max_leaves: 8,
            seed: Some(19),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        assert_eq!(estimator.members[0].layers.len(), 2);
        assert!(estimator.members[0].layers.iter().all(|layer| {
            !layer.tree.split_history.is_empty()
                && layer
                    .tree
                    .split_history
                    .iter()
                    .all(|split| split.gain.is_finite())
        }));
        for distribution in estimator.predict_density_grid(&x.slice(0, 5)).unwrap() {
            let mass = distribution
                .pdf_segments()
                .iter()
                .map(|(density, low, high)| density * (high - low))
                .sum::<f64>();
            assert!((mass - 1.0).abs() < 1e-6, "pdf integrates to {mass}");
        }
    }

    #[test]
    fn flow_fit_rejects_invalid_skew_weight() {
        let mut estimator = FlowPartitionTree {
            objective: SplitObjective::SkewKl { weight: 1.0 },
            ..Default::default()
        };
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))])
            .unwrap();
        let y = PTFrame::from_columns([("y", floats([0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.3, 0.7]))])
            .unwrap();
        assert!(
            estimator
                .fit_frames(&x, &y)
                .unwrap_err()
                .to_string()
                .contains("[0, 1)")
        );
    }

    #[test]
    fn flow_continuous_fit_accepts_every_split_objective() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))])
            .unwrap();
        let y = PTFrame::from_columns([("y", floats([0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.3, 0.7]))])
            .unwrap();
        for objective in [
            SplitObjective::Nll,
            SplitObjective::Mise,
            SplitObjective::SkewKl { weight: 0.1 },
            SplitObjective::JensenShannon,
            SplitObjective::Hellinger,
        ] {
            let mut estimator = FlowPartitionTree {
                objective,
                n_rounds: 1,
                n_members: 1,
                max_depth: 1,
                ..Default::default()
            };
            estimator.fit_frames(&x, &y).unwrap();
            assert_eq!(estimator.members.len(), 1);
            assert_eq!(estimator.members[0].layers.len(), 1);
            let prediction = estimator.predict(&x).unwrap();
            assert!(
                prediction
                    .batch()
                    .column_by_name("y")
                    .unwrap()
                    .as_primitive::<arrow_array::types::Float64Type>()
                    .iter()
                    .map(Option::unwrap)
                    .all(f64::is_finite)
            );
        }
    }

    fn fit_flow_objective_ranking_fixture(objective: Option<SplitObjective>) -> FlowPartitionTree {
        let x = PTFrame::from_columns([("x", floats(vec![0.0; 26]))]).unwrap();
        let mut outcomes = vec![0.0; 14];
        outcomes.extend(vec![0.5; 11]);
        outcomes.push(1.0);
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            n_members: 1,
            base_cdf_kind: BaseCdfKind::Affine,
            boundaries_expansion_factor: 0.0,
            max_depth: 1,
            max_leaves: 2,
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            min_samples_xy: 1.0,
            ..Default::default()
        };
        if let Some(objective) = objective {
            estimator.objective = objective;
        }
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    }

    fn flow_root_split(estimator: &FlowPartitionTree) -> (&crate::tree::SplitRecord, f64) {
        let tree = &estimator.members[0].layers[0].tree;
        assert_eq!(tree.split_history.len(), 1);
        let split = &tree.split_history[0];
        let threshold = tree.nodes[split.left_child_index]
            .cell
            .get_rule(flow_target_name())
            .unwrap()
            .as_any()
            .downcast_ref::<crate::rules::ContinuousInterval>()
            .unwrap()
            .high;
        (split, threshold)
    }

    #[test]
    fn flow_fit_uses_objective_to_rank_competing_target_cuts() {
        // The affine base maps the three target values to approximately
        // 0, 0.5, and 1, producing candidate cuts at 0.25 and 0.75.  Their
        // fixed (observed, reference) left masses are (14, 6.5) and
        // (25, 19.5), out of parent masses (26, 26).  Hand calculation gives:
        //
        //                  cut 0.25       cut 0.75
        // NLL gain          0.18905686     0.16691276
        // Hellinger gain    0.08950380     0.10546831
        //
        // Thus the public fit path must select different cuts. A silent NLL
        // fallback for Hellinger would select 0.25 and fail this test.
        let default = fit_flow_objective_ranking_fixture(None);
        let nll = fit_flow_objective_ranking_fixture(Some(SplitObjective::Nll));
        let hellinger = fit_flow_objective_ranking_fixture(Some(SplitObjective::Hellinger));

        let (default_split, default_cut) = flow_root_split(&default);
        let (nll_split, nll_cut) = flow_root_split(&nll);
        assert_eq!(default.objective, SplitObjective::Nll);
        assert_eq!(default_split.col_name, flow_target_name());
        assert_eq!(default_split.split_kind, SplitKind::YSplit);
        assert_eq!(nll_split.col_name, flow_target_name());
        assert_eq!(nll_split.split_kind, SplitKind::YSplit);
        assert_eq!(default_cut.to_bits(), nll_cut.to_bits());
        assert_eq!(default_split.gain.to_bits(), nll_split.gain.to_bits());
        assert!((nll_cut - 0.2500000000005).abs() <= 1e-15);
        assert!(
            (nll_split.gain - 0.18905685956118978).abs() <= 2e-12,
            "unexpected NLL gain {}",
            nll_split.gain
        );

        let (hellinger_split, hellinger_cut) = flow_root_split(&hellinger);
        assert_eq!(hellinger_split.col_name, flow_target_name());
        assert_eq!(hellinger_split.split_kind, SplitKind::YSplit);
        assert!((hellinger_cut - 0.75).abs() <= 1e-15);
        assert!(
            (hellinger_split.gain - 0.10546831364492246).abs() <= 1e-12,
            "unexpected Hellinger gain {}",
            hellinger_split.gain
        );
    }

    #[test]
    fn fit_requires_exactly_one_target_column() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0]))]).unwrap();
        let empty_y = x.select(&[]).unwrap();
        let multiple_y =
            PTFrame::from_columns([("y", floats([0.0, 1.0])), ("z", floats([1.0, 2.0]))]).unwrap();

        let empty_error = FlowPartitionTree::default()
            .fit_frames(&x, &empty_y)
            .unwrap_err()
            .to_string();
        assert!(
            empty_error.contains("exactly one target column"),
            "{empty_error}"
        );

        let multiple_error = FlowPartitionTree::default()
            .fit_frames(&x, &multiple_y)
            .unwrap_err()
            .to_string();
        assert!(
            multiple_error.contains("exactly one target column"),
            "{multiple_error}"
        );
    }

    #[test]
    fn fit_rejects_nonfinite_target_outcomes_with_original_rows() {
        let x = PTFrame::from_columns([(
            "x",
            floats((0..21).map(|row| row as f64).collect::<Vec<_>>()),
        )])
        .unwrap();
        for dtype_overrides in [HashMap::new(), quantized_override(0.5)] {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                // This ordering is the smallest prefix of the seeded Python
                // regression fixture that exposes eager sorting before validation.
                let mut outcomes = vec![
                    13.0, 3.0, 2.0, 6.0, 17.0, 0.0, 0.0, 4.0, 5.0, 18.0, 10.0, 1.0, 12.0, 19.0,
                    9.0, 7.0, 16.0, 8.0, 14.0, 11.0, 15.0,
                ];
                outcomes[5] = invalid;
                let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
                let error = FlowPartitionTree {
                    n_rounds: 1,
                    n_members: 1,
                    dtype_overrides: dtype_overrides.clone(),
                    ..Default::default()
                }
                .fit_frames(&x, &y)
                .unwrap_err();
                let FitError::InvalidInput(message) = error else {
                    panic!("expected FitError::InvalidInput, got {error:?}");
                };
                assert!(message.contains("finite"), "{message}");
                assert!(message.contains("row 5"), "{message}");
            }
        }
    }

    #[test]
    fn fit_rejects_null_target_at_its_original_row() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
        let y = PTFrame::from_columns([("y", floats([Some(0.0), Some(1.0), None, Some(3.0)]))])
            .unwrap();
        let error = FlowPartitionTree {
            n_rounds: 1,
            ..Default::default()
        }
        .fit_frames(&x, &y)
        .unwrap_err()
        .to_string();

        assert!(error.contains("must be non-null"), "{error}");
        assert!(error.contains("row 2"), "{error}");
    }

    #[test]
    fn quantized_validation_extreme_expands_fitted_domain_and_has_finite_loss() {
        let n_rows = 40;
        let seed = 23;
        let (_, validation) = holdout_indices(n_rows, 8, Some(seed));
        let mut outcomes = vec![0.0; n_rows];
        outcomes[validation[0]] = 100.0;
        let x = PTFrame::from_columns([(
            "x",
            floats((0..n_rows).map(|row| row as f64).collect::<Vec<_>>()),
        )])
        .unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            n_members: 1,
            validation_fraction: Some(0.2),
            boundaries_expansion_factor: 0.0,
            seed: Some(seed),
            dtype_overrides: quantized_override(1.0),
            ..Default::default()
        };

        estimator.fit_frames(&x, &y).unwrap();

        assert_eq!(estimator.quantized_domain_indices(), Some((0, 100)));
        assert!(
            estimator.validation_losses()[0]
                .iter()
                .all(|loss| loss.is_finite()),
            "validation losses were {:?}",
            estimator.validation_losses()[0]
        );
    }

    #[test]
    fn quantized_mae_and_crps_validation_extreme_has_finite_loss() {
        let n_rows = 40;
        let seed = 23;
        let (_, validation) = holdout_indices(n_rows, 8, Some(seed));
        let mut outcomes = vec![0.0; n_rows];
        outcomes[validation[0]] = 100.0;
        let x = PTFrame::from_columns([(
            "x",
            floats((0..n_rows).map(|row| row as f64).collect::<Vec<_>>()),
        )])
        .unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        for validation_criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
            let mut estimator = FlowPartitionTree {
                n_rounds: 1,
                n_members: 1,
                validation_fraction: Some(0.2),
                validation_criterion,
                boundaries_expansion_factor: 0.0,
                seed: Some(seed),
                dtype_overrides: quantized_override(1.0),
                ..Default::default()
            };

            estimator.fit_frames(&x, &y).unwrap();

            assert_eq!(estimator.quantized_domain_indices(), Some((0, 100)));
            assert!(
                estimator.validation_losses()[0]
                    .iter()
                    .all(|loss| loss.is_finite()),
                "{validation_criterion:?}: {:?}",
                estimator.validation_losses()[0]
            );
        }
    }

    #[test]
    fn quantized_target_uses_equal_base_mass_across_the_grid() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0, 4.0]))]).unwrap();
        let y = PTFrame::from_columns([("y", floats([-1.0, 0.0, 0.0, 1.0, 1.0]))]).unwrap();

        for base_cdf_kind in [
            BaseCdfKind::Marginal,
            BaseCdfKind::MarginalExpanded,
            BaseCdfKind::Affine,
        ] {
            let mut estimator = FlowPartitionTree {
                n_rounds: 1,
                n_members: 1,
                base_cdf_kind,
                boundaries_expansion_factor: 0.0,
                dtype_overrides: quantized_override(1.0),
                ..Default::default()
            };
            estimator.fit_frames(&x, &y).unwrap();
            let base = estimator.quantized_base().unwrap();
            for value in [-1.0, 0.0, 1.0] {
                assert!((base.project(value).unwrap().width() - 1.0 / 3.0).abs() < 1e-15);
            }
        }
    }

    fn density_equivalence_tolerance(actual: f64, reference: f64) -> f64 {
        DENSITY_EQUIVALENCE_ABSOLUTE_TOLERANCE
            + DENSITY_EQUIVALENCE_RELATIVE_TOLERANCE * actual.abs().max(reference.abs())
    }

    fn checked_density_component_difference(
        row: usize,
        segment: usize,
        component: usize,
        actual: f64,
        reference: f64,
    ) -> f64 {
        assert!(
            actual.is_finite(),
            "row {row}, segment {segment}, component {component}: optimized density component is non-finite: {actual}"
        );
        assert!(
            reference.is_finite(),
            "row {row}, segment {segment}, component {component}: reference density component is non-finite: {reference}"
        );
        let difference = (actual - reference).abs();
        assert!(
            difference.is_finite(),
            "row {row}, segment {segment}, component {component}: density component difference is non-finite: {actual} versus {reference}"
        );
        let tolerance = density_equivalence_tolerance(actual, reference);
        assert!(
            difference <= tolerance,
            "row {row}, segment {segment}, component {component}: {actual} != {reference}; difference {difference} exceeds combined tolerance {tolerance}"
        );
        difference
    }

    #[test]
    fn validation_config_resolves_holdout_and_rejects_invalid_fraction_or_patience() {
        let mut est = FlowPartitionTree::default();

        est.early_stopping_rounds = Some(1);
        assert_eq!(est.validation_size(100, None).unwrap(), Some(15));
        est.validation_fraction = Some(0.0);
        assert!(est.validation_size(100, None).is_err());

        est.validation_fraction = Some(0.2);
        est.early_stopping_rounds = Some(0);
        let err = est.validation_size(100, None).unwrap_err();
        assert!(err.to_string().contains("positive"));

        est.early_stopping_rounds = None;
        est.validation_fraction = Some(0.5);
        let err = est.validation_size(100, None).unwrap_err();
        assert!(err.to_string().contains("[0, 0.5)"));

        est.validation_fraction = Some(f64::NAN);
        let err = est.validation_size(100, None).unwrap_err();
        assert!(err.to_string().contains("[0, 0.5)"));

        est.validation_fraction = Some(0.1);
        assert_eq!(est.validation_size(70, None).unwrap(), Some(7));
    }

    #[test]
    fn validation_size_zero_disables_the_fold() {
        for validation_criterion in [
            ValidationCriterion::Nll,
            ValidationCriterion::Crps,
            ValidationCriterion::Mae,
        ] {
            let est = FlowPartitionTree {
                validation_criterion,
                validation_fraction: Some(0.0),
                early_stopping_rounds: None,
                ..Default::default()
            };
            assert_eq!(est.validation_size(100, None).unwrap(), None);
        }
    }

    #[test]
    fn physical_mass_segments_merge_an_overflowing_subnormal_density() {
        let smallest_positive = f64::from_bits(1);
        let intervals = [
            (0.0, smallest_positive, 0.25),
            (smallest_positive, 0.5, 0.25),
            (0.5, 1.0, 0.5),
        ];

        let physical =
            finite_physical_mass_segments(intervals.into_iter(), intervals.len()).unwrap();

        assert_eq!(physical, vec![(0.0, 0.5, 0.5), (0.5, 1.0, 0.5)]);
        assert!(
            physical
                .iter()
                .all(|(low, high, mass)| (mass / (high - low)).is_finite())
        );
        assert_eq!(physical.iter().map(|(_, _, mass)| mass).sum::<f64>(), 1.0);
    }

    #[test]
    fn physical_mass_segments_merge_terminal_collapsed_mass_backward() {
        let intervals = [(0.0, 0.5, 0.5), (0.5, 1.0, 0.25), (1.0, 1.0, 0.25)];

        let physical =
            finite_physical_mass_segments(intervals.into_iter(), intervals.len()).unwrap();

        assert_eq!(physical.len(), 2);
        assert_eq!(physical.iter().map(|(_, _, mass)| mass).sum::<f64>(), 1.0);
        assert!(
            physical
                .iter()
                .all(|(low, high, mass)| high > low && (mass / (high - low)).is_finite())
        );
    }

    #[test]
    fn random_pair_members_are_seeded_and_keep_the_anchor() {
        let (x, y) = toy_data(160);
        let mut pairs = FlowPartitionTree {
            n_rounds: 2,
            max_leaves: 6,
            n_members: 3,
            member_pair_budget: Some(4),
            seed: Some(37),
            ..Default::default()
        };
        pairs.fit_frames(&x, &y).unwrap();

        let mut repeat = pairs.clone();
        repeat.fit_frames(&x, &y).unwrap();
        for (a, b) in pairs.members.iter().zip(&repeat.members) {
            assert_eq!(
                canonical_json_bytes(&a.layers),
                canonical_json_bytes(&b.layers)
            );
        }
        repeat.seed = Some(38);
        repeat.fit_frames(&x, &y).unwrap();
        assert_ne!(
            canonical_json_bytes(&pairs.members[1].layers),
            canonical_json_bytes(&repeat.members[1].layers)
        );
        assert_ne!(
            canonical_json_bytes(&pairs.members[1].layers),
            canonical_json_bytes(&pairs.members[2].layers)
        );
        let mut anchor = FlowPartitionTree {
            member_pair_budget: None,
            n_members: 1,
            ..pairs.clone()
        };
        anchor.fit_frames(&x, &y).unwrap();
        assert_eq!(
            canonical_json_bytes(&pairs.members[0].layers),
            canonical_json_bytes(&anchor.members[0].layers)
        );
        pairs.seed = None;
        assert!(pairs.resolved_fit_seed().is_some());
        let mut quantized = FlowPartitionTree {
            dtype_overrides: quantized_override(0.5),
            seed: Some(11),
            ..pairs.clone()
        };
        quantized.fit_frames(&x, &y).unwrap();
        assert_ne!(
            canonical_json_bytes(&quantized.members[0].layers),
            canonical_json_bytes(&quantized.members[1].layers)
        );
        assert_ne!(
            canonical_json_bytes(&quantized.members[1].layers),
            canonical_json_bytes(&quantized.members[2].layers)
        );
        pairs.seed = None;
        pairs.member_pair_budget = Some(0);
        assert!(
            pairs
                .fit_frames(&x, &y)
                .unwrap_err()
                .to_string()
                .contains("member_pair_budget")
        );
    }

    #[test]
    fn no_pair_budget_makes_every_member_exhaustive() {
        let (x, y) = toy_data(160);
        let mut plain = FlowPartitionTree {
            n_rounds: 2,
            max_leaves: 4,
            n_members: 9,
            member_pair_budget: None,
            seed: Some(37),
            ..Default::default()
        };
        plain.fit_frames(&x, &y).unwrap();
        let mut single = FlowPartitionTree {
            n_members: 1,
            ..plain.clone()
        };
        single.fit_frames(&x, &y).unwrap();
        let anchor = canonical_json_bytes(&single.members[0].layers);
        for member in &plain.members {
            assert_eq!(
                canonical_json_bytes(&member.layers),
                anchor,
                "exhaustive members must all reproduce the anchor",
            );
        }
    }

    #[test]
    fn single_member_fit_matches_the_ensemble_anchor() {
        let (x, y) = toy_data(180);
        let mut ensemble = FlowPartitionTree {
            n_rounds: 2,
            max_leaves: 4,
            n_members: 5,
            seed: Some(191),
            ..Default::default()
        };
        ensemble.fit_frames(&x, &y).unwrap();
        let mut single = FlowPartitionTree {
            n_members: 1,
            ..ensemble.clone()
        };
        single.fit_frames(&x, &y).unwrap();

        assert_eq!(ensemble.n_members(), 5);
        assert_eq!(single.n_members(), 1);
        assert_eq!(
            canonical_json_bytes(&ensemble.members[0].layers),
            canonical_json_bytes(&single.members[0].layers),
            "the anchor member must be independent of the ensemble size",
        );
    }

    fn canonical_json_bytes(value: &impl serde::Serialize) -> Vec<u8> {
        serde_json::to_vec(&serde_json::to_value(value).unwrap()).unwrap()
    }

    #[test]
    fn prepared_member_inputs_borrow_the_same_shared_fit_artifacts() {
        let (x, y) = toy_data(80);
        let est = FlowPartitionTree {
            validation_fraction: Some(0.2),
            x_split_backend: XSplitBackend::Histogram,
            x_max_bins: 8,
            seed: Some(91),
            ..Default::default()
        };
        let (_, prepared) = est
            .prepare_fit(&x, &y, est.resolved_fit_seed(), None)
            .unwrap();

        let first = prepared.member_inputs(Arc::new(DTypeRegistry::default()));
        let second = prepared.member_inputs(Arc::new(DTypeRegistry::default()));

        assert!(std::ptr::eq(
            first.training_features,
            second.training_features,
        ));
        assert!(std::ptr::eq(
            first.validation.unwrap().view,
            second.validation.unwrap().view
        ));
        assert!(std::ptr::eq(
            first.x_strategy.unwrap(),
            second.x_strategy.unwrap()
        ));
        assert_eq!(first.resolved_seed, Some(91));
        assert_eq!(second.resolved_seed, Some(91));
        assert_eq!(
            est.layer_builder_config(
                first.resolved_seed,
                2,
                est.learning_rate.rate_at(2, est.n_rounds),
            )
            .seed,
            est.layer_builder_config(
                second.resolved_seed,
                2,
                est.learning_rate.rate_at(2, est.n_rounds),
            )
            .seed
        );
    }

    #[test]
    fn prepared_fit_materializes_the_reusable_training_features() {
        let (x, y) = toy_data(32);
        let mut est = FlowPartitionTree {
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            ..Default::default()
        };
        est.dtype_overrides.insert(
            "x0".to_string(),
            LogicalDType::quantized_continuous(0.25).unwrap(),
        );

        let (_, prepared) = est.prepare_fit(&x, &y, None, None).unwrap();
        let direct = NativeDataset::presorted(&x, &est.dtype_overrides).unwrap();

        assert_eq!(prepared.training_features.n_rows(), direct.n_rows());
        assert_eq!(
            prepared.training_features.column_names(),
            direct.column_names()
        );
        for name in direct.column_names() {
            assert_eq!(
                prepared
                    .training_features
                    .column(name)
                    .unwrap()
                    .logical_dtype(),
                direct.column(name).unwrap().logical_dtype(),
            );
            assert_eq!(
                prepared.training_features.sorted_indices(name),
                direct.sorted_indices(name)
            );
        }
    }

    #[test]
    fn fit_all_members_contextualizes_the_failing_index() {
        let error = fit_all_members(5, |member_index| {
            if member_index == 2 {
                Err(FitError::Numerical("sentinel".to_string()))
            } else {
                Ok(FlowMember {
                    layers: Vec::new(),
                    validation_losses: Vec::new(),
                })
            }
        })
        .unwrap_err();

        let message = error.to_string();
        assert!(message.contains("member 2"), "{message}");

        assert!(message.contains("sentinel"), "{message}");
    }

    #[test]
    fn fit_all_members_contextualizes_direct_one_member_errors() {
        let error = fit_all_members(1, |_| {
            Err(FitError::Numerical("single sentinel".to_string()))
        })
        .unwrap_err();

        let message = error.to_string();
        assert!(message.contains("member 0"), "{message}");

        assert!(message.contains("single sentinel"), "{message}");
    }

    #[test]
    fn fit_all_members_preserves_member_order() {
        let members = fit_all_members(5, |index| {
            Ok(FlowMember {
                layers: Vec::new(),
                validation_losses: vec![index as f64],
            })
        })
        .unwrap();

        assert_eq!(
            members
                .into_iter()
                .map(|member| member.validation_losses[0])
                .collect::<Vec<_>>(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn layer_builder_forwards_sampling_config_and_varies_seed() {
        let est = FlowPartitionTree {
            row_subsampling_per_tree: Some(0.6),
            row_subsampling_per_tree_with_replacement: false,
            col_subsample_per_node: Some(0.5),
            max_candidate_split_points: Some(17),
            min_samples_split: 9.0,
            seed: Some(23),
            ..Default::default()
        };

        let first = est.layer_builder_config(est.seed, 0, 0.3);
        let second = est.layer_builder_config(est.seed, 1, 0.3);
        assert_eq!(first.row_subsampling_per_tree, Some(0.6));
        assert!(!first.row_subsampling_per_tree_with_replacement);
        assert_eq!(first.col_subsample_per_node, Some(0.5));
        assert_eq!(first.max_candidate_split_points, Some(17));
        assert_eq!(first.restrictions.min_samples_split, 9.0);
        assert_eq!(first.seed, Some(23));
        assert_ne!(first.seed, second.seed);
    }

    #[test]
    fn layer_builder_retains_seed_when_sampling_is_disabled() {
        for fraction in [None, Some(1.0)] {
            let est = FlowPartitionTree {
                seed: Some(23),
                col_subsample_per_tree: fraction,
                col_subsample_per_node: fraction,
                ..Default::default()
            };
            assert_eq!(est.layer_builder_config(est.seed, 4, 0.3).seed, Some(23));
        }
    }

    #[test]
    fn holdout_indices_are_seeded_disjoint_and_complete() {
        let (train_a, val_a) = holdout_indices(40, 10, Some(17));
        let (train_b, val_b) = holdout_indices(40, 10, Some(17));
        let (train_c, val_c) = holdout_indices(40, 10, Some(18));

        assert_eq!((train_a.clone(), val_a.clone()), (train_b, val_b));
        assert_ne!((train_a.clone(), val_a.clone()), (train_c, val_c));
        assert_eq!(train_a.len(), 30);
        assert_eq!(val_a.len(), 10);

        let mut all = train_a;
        all.extend(val_a);
        all.sort_unstable();
        assert_eq!(all, (0..40).collect::<Vec<_>>());
    }

    #[test]
    fn holdout_without_seed_uses_a_fixed_fallback() {
        assert_eq!(
            holdout_indices(40, 10, None),
            holdout_indices(40, 10, Some(0))
        );
    }

    fn toy_data(n: usize) -> (PTFrame, PTFrame) {
        let x: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
        // Heteroscedastic-ish target depending on x.
        let y: Vec<f64> = (0..n)
            .map(|i| (i % 10) as f64 + ((i % 3) as f64) * 0.5)
            .collect();
        let xdf = PTFrame::from_columns([("x0", floats(x))]).unwrap();
        let ydf = PTFrame::from_columns([("y", floats(y))]).unwrap();
        (xdf, ydf)
    }

    #[test]
    fn balanced_ensemble_maps_match_all_member_oracle() {
        let (x, y) = toy_data(160);
        let query = x.slice(0, 16);

        for n_members in [1_usize, 3, 9, 17] {
            let mut estimator = FlowPartitionTree {
                n_rounds: 6,
                max_depth: 3,
                max_leaves: 6,
                n_members,
                seed: Some(181),
                ..Default::default()
            };
            estimator.fit_frames(&x, &y).unwrap();
            assert_eq!(estimator.n_members(), n_members);

            let expected = estimator.ensemble_terminal_maps_reference(&query).unwrap();
            let view = NativeDataset::presorted(&query, &Default::default()).unwrap();
            let actual = predict::ensemble_terminal_maps(&estimator.members, &view).unwrap();
            assert_eq!(actual.len(), query.height());
            assert_eq!(expected.len(), query.height());

            for (actual, expected) in actual.iter().zip(&expected) {
                let mut knots = actual.knots_x.clone();
                knots.extend_from_slice(&expected.knots_x);
                knots.sort_by(f64::total_cmp);
                knots.dedup();
                for knot in knots {
                    assert!(
                        (actual.eval(knot) - expected.eval(knot)).abs() <= 1e-12,
                        "mixture CDF mismatch at knot {knot} with {} members: actual {}, expected {}, difference {}",
                        estimator.n_members(),
                        actual.eval(knot),
                        expected.eval(knot),
                        (actual.eval(knot) - expected.eval(knot)).abs(),
                    );
                }
            }
        }
    }

    #[test]
    fn direct_ensemble_cdf_matches_exact_mixture_map() {
        let (x, y) = toy_data(160);
        let mut estimator = FlowPartitionTree {
            n_rounds: 6,
            n_members: 9,
            max_depth: 3,
            max_leaves: 6,
            seed: Some(191),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        let query = x.slice(0, 24);
        let outcomes = (0..query.height())
            .map(|row| -1.0 + row as f64 / 8.0)
            .collect::<Vec<_>>();
        let base = estimator.continuous_base().unwrap();
        let expected = estimator
            .ensemble_terminal_maps_reference(&query)
            .unwrap()
            .into_iter()
            .zip(&outcomes)
            .map(|(map, &outcome)| map.eval(base.probability(outcome)))
            .collect::<Vec<_>>();

        let initial_values = outcomes
            .iter()
            .map(|&outcome| base.probability(outcome))
            .collect::<Vec<_>>();
        let view = NativeDataset::presorted(&query, &Default::default()).unwrap();
        let direct =
            predict::ensemble_transport_values(&estimator.members, &view, &initial_values).unwrap();
        let public = estimator.predict_cdf(&query, &outcomes).unwrap();

        for ((direct, public), expected) in direct.iter().zip(public).zip(expected) {
            assert!((direct - expected).abs() <= 1e-12);
            assert!((public - expected).abs() <= 1e-12);
        }
    }

    #[test]
    fn direct_ensemble_means_match_exact_distribution() {
        let (x, y) = toy_data(160);
        let query = x.slice(0, 24);

        for base_kind in [
            BaseCdfKind::Affine,
            BaseCdfKind::Marginal,
            BaseCdfKind::MarginalExpanded,
        ] {
            let mut estimator = FlowPartitionTree {
                n_rounds: 6,
                n_members: 3,
                base_cdf_kind: base_kind,
                boundaries_expansion_factor: 0.0,
                max_depth: 3,
                max_leaves: 6,
                seed: Some(193),
                ..Default::default()
            };
            estimator.fit_frames(&x, &y).unwrap();

            let target_name = target_name("y");
            let expected = estimator
                .predict_density_grid(&query)
                .unwrap()
                .iter()
                .map(|distribution| distribution.mean_vector()[&target_name][0])
                .collect::<Vec<_>>();
            let view = NativeDataset::presorted(&query, &Default::default()).unwrap();
            let direct = predict::ensemble_means(
                &estimator.members,
                &view,
                estimator.continuous_base().unwrap(),
            )
            .unwrap();
            let public = estimator
                .predict(&query)
                .unwrap()
                .batch()
                .column_by_name("y")
                .unwrap()
                .as_primitive::<arrow_array::types::Float64Type>()
                .iter()
                .map(Option::unwrap)
                .collect::<Vec<_>>();
            let tolerance = 1e-9;

            for ((direct, public), expected) in direct.iter().zip(public).zip(expected) {
                assert!((direct - expected).abs() <= tolerance);
                assert!((public - expected).abs() <= tolerance);
            }
        }
    }

    fn target_interval(low: f64, high: f64) -> Box<dyn DynRule> {
        Box::new(ContinuousInterval::new(
            low,
            high,
            true,
            true,
            Some((0.0, 1.0)),
            false,
        ))
    }

    fn hand_built_layer(split: f64, left_mass: f64) -> FlowLayer {
        let root = FittedNode {
            cell: Cell::new().with_rule(flow_target_name(), target_interval(0.0, 1.0)),
            w_xy: 1.0,
            w_x: 1.0,
            w_y: 1.0,
            depth: 0,
            parent: None,
            left_child: Some(1),
            right_child: Some(2),
            is_leaf: false,
            split_col: Some(flow_target_name().to_string()),
            split_kind: Some(SplitKind::YSplit),
        };
        let left = FittedNode {
            cell: Cell::new().with_rule(flow_target_name(), target_interval(0.0, split)),
            w_xy: left_mass,
            w_x: 1.0,
            w_y: left_mass,
            depth: 1,
            parent: Some(0),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        let right = FittedNode {
            cell: Cell::new().with_rule(flow_target_name(), target_interval(split, 1.0)),
            w_xy: 1.0 - left_mass,
            w_x: 1.0,
            w_y: 1.0 - left_mass,
            depth: 1,
            parent: Some(0),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        FlowLayer::new(
            Tree {
                nodes: vec![root, left, right],
                leaves: vec![1, 2],
                split_history: Vec::new(),
            },
            1.0,
            0.0,
            0.0,
        )
    }

    fn hand_built_two_member_estimator() -> FlowPartitionTree {
        FlowPartitionTree {
            base_cdf: Some(FlowOutcomeBase::Continuous(BaseCdf::Affine {
                lo: 0.0,
                hi: 1.0,
            })),
            target_kind: Some(FlowTargetKind::Continuous),
            feature_schema: Some(vec![("x0".into(), LogicalDType::Continuous)]),
            feature_category_labels: Some(HashMap::new()),
            members: vec![
                FlowMember {
                    layers: vec![hand_built_layer(0.4, 0.7)],
                    validation_losses: Vec::new(),
                },
                FlowMember {
                    layers: vec![hand_built_layer(0.7, 0.2)],
                    validation_losses: Vec::new(),
                },
            ],
            y_col: Some("y".to_string()),
            ..Default::default()
        }
    }

    fn only_member(estimator: &FlowPartitionTree, member: usize) -> FlowPartitionTree {
        let mut singleton = estimator.clone();
        singleton.members = vec![estimator.members[member].clone()];
        singleton
    }

    #[test]
    fn conditional_queries_follow_the_layer_chain_rule_on_the_outcome_scale() {
        let mut estimator = only_member(&hand_built_two_member_estimator(), 0);
        estimator.members[0].layers = vec![hand_built_layer(0.5, 0.25)];
        let x = PTFrame::from_columns([("x0", floats([1.0, 2.0]))]).unwrap();
        let y = PTFrame::from_columns([("y", floats([0.25, 0.75]))]).unwrap();
        for (expected_pdf, expected_cdf) in [
            ([0.5, 1.5], [0.125, 0.625]),
            ([0.25, 2.25], [0.0625, 0.4375]),
        ] {
            let laws = estimator.predict_distribution(&x).unwrap();
            for (actual, expected) in [
                (laws.density(&y).unwrap(), expected_pdf),
                (estimator.predict_density(&x, &y).unwrap(), expected_pdf),
                (laws.cdf(&y).unwrap(), expected_cdf),
                (
                    laws.quantile(&expected_cdf)
                        .unwrap()
                        .batch()
                        .column_by_name("y")
                        .unwrap()
                        .as_primitive::<arrow_array::types::Float64Type>()
                        .iter()
                        .map(Option::unwrap)
                        .collect(),
                    [0.25, 0.75],
                ),
            ] {
                for (value, reference) in actual.into_iter().zip(expected) {
                    assert!((value - reference).abs() <= 8.0 * f64::EPSILON);
                }
            }
            assert!(laws.probability_mass(&y).is_err());
            estimator.members[0]
                .layers
                .push(hand_built_layer(0.5, 0.25));
        }
    }

    fn hand_built_two_member_quantized_estimator() -> FlowPartitionTree {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = QuantizedFlowBase::fit(&[0.0, 1.0], spec, 0.0).unwrap();
        let domain_idx = base.domain_indices();
        FlowPartitionTree {
            base_cdf: Some(FlowOutcomeBase::Quantized(base)),
            feature_schema: Some(vec![("x".into(), LogicalDType::Continuous)]),
            target_kind: Some(FlowTargetKind::QuantizedContinuous {
                resolution: 1.0,
                domain_idx,
            }),
            feature_category_labels: Some(HashMap::new()),
            members: vec![
                FlowMember {
                    layers: vec![hand_built_layer(0.5, 0.9)],
                    validation_losses: Vec::new(),
                },
                FlowMember {
                    layers: vec![hand_built_layer(0.5, 0.1)],
                    validation_losses: Vec::new(),
                },
            ],
            y_col: Some("y".to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn quantized_prediction_averages_all_three_member_means() {
        let mut estimator = hand_built_two_member_quantized_estimator();
        estimator.members.push(estimator.members[1].clone());
        let x = PTFrame::from_columns([("x", floats([1., 2.]))]).unwrap();
        let predictions = estimator.predict(&x).unwrap();
        let values = predictions
            .batch()
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        for (mean, law) in values
            .iter()
            .zip(estimator.predict_quantized_proba(&x).unwrap())
        {
            assert!((mean.unwrap() - law.quantized_mean().unwrap()).abs() < 1e-12);
        }
    }

    fn density_at(distribution: &PiecewiseConstantDistribution, y: f64) -> f64 {
        distribution
            .pdf_segments()
            .into_iter()
            .find_map(|(density, low, high)| (low < y && y < high).then_some(density))
            .unwrap_or(0.0)
    }

    #[test]
    fn hand_built_ensemble_cdf_and_density_are_member_law_averages() {
        let ensemble = hand_built_two_member_estimator();
        let first = only_member(&ensemble, 0);
        let second = only_member(&ensemble, 1);
        let query = PTFrame::from_columns([("x0", floats([0.0, 1.0, 2.0]))]).unwrap();
        let view = NativeDataset::presorted(&query, &Default::default()).unwrap();
        let first_maps = first.members[0].terminal_maps(&view).unwrap();
        let second_maps = second.members[0].terminal_maps(&view).unwrap();
        let ensemble_density = ensemble.predict_density_grid(&query).unwrap();

        for y in [0.1, 0.3, 0.5, 0.6, 0.8, 0.9] {
            let outcomes = vec![y; query.height()];
            let ensemble_cdf = ensemble.predict_cdf(&query, &outcomes).unwrap();

            for row in 0..query.height() {
                let expected_cdf = 0.5 * (first_maps[row].eval(y) + second_maps[row].eval(y));
                assert!(
                    (ensemble_cdf[row] - expected_cdf).abs() < 1e-12,
                    "row {row}, y {y}: ensemble CDF {} != member average {expected_cdf}",
                    ensemble_cdf[row]
                );

                let expected_density = 0.5 * (first_maps[row].slope(y) + second_maps[row].slope(y));
                let actual_density = density_at(&ensemble_density[row], y);
                assert!(
                    (actual_density - expected_density).abs() < 1e-12,
                    "row {row}, y {y}: ensemble density {actual_density} != member average {expected_density}"
                );
            }
        }
    }

    #[test]
    fn ensemble_quantile_inverts_the_mixture_instead_of_averaging_member_quantiles() {
        let ensemble = hand_built_two_member_estimator();
        let query = PTFrame::from_columns([("x0", floats([0.0]))]).unwrap();

        let mixture_median = ensemble.predict_quantiles(&query, &[0.5]).unwrap()[0][0];
        let first_median = only_member(&ensemble, 0)
            .predict_quantiles(&query, &[0.5])
            .unwrap()[0][0];
        let second_median = only_member(&ensemble, 1)
            .predict_quantiles(&query, &[0.5])
            .unwrap()[0][0];

        assert!((mixture_median - 7.0 / 11.0).abs() < 1e-12);
        assert!((mixture_median - 0.5 * (first_median + second_median)).abs() > 0.05);
    }

    #[test]
    fn quantized_ensemble_quantile_inverts_mixture_instead_of_averaging_members() {
        let ensemble = hand_built_two_member_quantized_estimator();
        let query = PTFrame::from_columns([("x", floats([0.0]))]).unwrap();

        let mixture = ensemble.predict_quantiles(&query, &[0.5]).unwrap()[0][0];
        let first = only_member(&ensemble, 0)
            .predict_quantiles(&query, &[0.5])
            .unwrap()[0][0];
        let second = only_member(&ensemble, 1)
            .predict_quantiles(&query, &[0.5])
            .unwrap()[0][0];

        assert!(mixture == 0.0 || mixture == 1.0);
        assert_eq!(0.5 * (first + second), 0.5);
        assert_ne!(mixture, 0.5 * (first + second));
    }

    #[test]
    fn ensemble_density_segments_retain_one_ulp_member_knots() {
        let low = f64::from_bits(0.5_f64.to_bits() + 1);
        let high = f64::from_bits(low.to_bits() + 1);
        let mut estimator = hand_built_two_member_estimator();
        estimator.members[0].layers = vec![hand_built_layer(low, 0.2)];
        estimator.members[1].layers = vec![hand_built_layer(high, 0.9)];
        let query = PTFrame::from_columns([("x0", floats([0.0]))]).unwrap();

        let segments = estimator.predict_unit_density_segments(&query).unwrap();
        let averaged = estimator.ensemble_terminal_maps(&query).unwrap();
        let expected_narrow_density =
            (averaged[0].knots_y[2] - averaged[0].knots_y[1]) / (high - low);

        assert_eq!((0.5 * (low + high)).to_bits(), high.to_bits());
        assert_eq!(segments[0].len(), 3);
        assert_eq!(segments[0][0].1.to_bits(), low.to_bits());
        assert_eq!(segments[0][1].0.to_bits(), low.to_bits());
        assert_eq!(segments[0][1].1.to_bits(), high.to_bits());
        assert!(
            (segments[0][1].2 - expected_narrow_density).abs() < 1e-12,
            "one-ULP interval density {} != averaged-map slope {expected_narrow_density}",
            segments[0][1].2
        );
        assert_eq!(segments[0][2].0.to_bits(), high.to_bits());
    }

    #[test]
    fn one_member_ordinary_fit_matches_its_direct_terminal_map_law() {
        let (x, y) = toy_data(200);
        let mut estimator = FlowPartitionTree {
            n_rounds: 8,
            n_members: 1,
            seed: Some(83),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        let query = PTFrame::from_columns([("x0", floats([1.0, 4.0, 8.0]))]).unwrap();
        let outcomes = [1.5, 5.0, 8.5];
        let alphas = [0.1, 0.5, 0.9];
        let base = estimator.continuous_base().unwrap();
        let terminal_maps = estimator.members[0]
            .terminal_maps(&NativeDataset::presorted(&query, &Default::default()).unwrap())
            .unwrap();

        let cdf = estimator.predict_cdf(&query, &outcomes).unwrap();
        let quantiles = estimator.predict_quantiles(&query, &alphas).unwrap();
        let density_segments = estimator.predict_unit_density_segments(&query).unwrap();

        for row in 0..query.height() {
            let map = &terminal_maps[row];
            assert!(
                (cdf[row] - map.eval(base.probability(outcomes[row]))).abs() < 1e-14,
                "row {row}: CDF does not evaluate the completed member map"
            );
            for (alpha_index, &alpha) in alphas.iter().enumerate() {
                let expected = base.inverse(map.invert(alpha));
                assert!(
                    (quantiles[row][alpha_index] - expected).abs() < 1e-14,
                    "row {row}, alpha {alpha}: quantile does not invert the completed member map"
                );
            }
            for &(low, high, density) in &density_segments[row] {
                let midpoint = 0.5 * (low + high);
                assert!(
                    (density - map.slope(midpoint)).abs() < 1e-14,
                    "row {row}, interval ({low}, {high}]: density does not use terminal-map slope"
                );
            }
        }
    }

    #[test]
    fn default_fit_installs_anchor_and_random_pair_members() {
        let (x, y) = toy_data(100);
        let mut est = FlowPartitionTree {
            n_rounds: 3,
            seed: Some(7),
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();

        assert_eq!(est.n_members(), 5);

        assert_eq!(est.member_layer_counts(), vec![3; 5]);
        assert_eq!(est.fitted_learning_rates().len(), 5);
    }

    fn split_signature_bits(est: &FlowPartitionTree) -> Vec<Vec<(String, SplitKind, u64)>> {
        est.members[0]
            .layers
            .iter()
            .map(|layer| {
                layer
                    .tree
                    .split_history
                    .iter()
                    .map(|split| {
                        (
                            split.col_name.clone(),
                            split.split_kind,
                            split.gain.to_bits(),
                        )
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn flow_x_backend_defaults_to_histogram_and_256() {
        let mut est = FlowPartitionTree::default();
        assert_eq!(est.x_split_backend, XSplitBackend::Histogram);
        assert_eq!(est.x_max_bins, 256);

        est.x_split_backend = XSplitBackend::Exact;
        assert_eq!(
            est.layer_builder_config(None, 0, 1.0).x_split_backend,
            XSplitBackend::Exact
        );
    }

    #[test]
    fn flow_rejects_invalid_x_max_bins_even_in_exact_mode() {
        let (x, y) = toy_data(32);
        let mut est = FlowPartitionTree {
            x_split_backend: XSplitBackend::Exact,
            x_max_bins: 1,
            ..Default::default()
        };

        let error = est.fit_frames(&x, &y).unwrap_err();

        assert!(error.to_string().contains("x_max_bins"));
    }

    #[test]
    fn histogram_flow_is_seed_deterministic() {
        let (x, y) = toy_data(320);
        let fit = || {
            let mut est = FlowPartitionTree {
                n_rounds: 6,
                max_depth: 3,
                max_leaves: 8,
                x_split_backend: XSplitBackend::Histogram,
                x_max_bins: 32,
                seed: Some(19),
                ..Default::default()
            };
            est.fit_frames(&x, &y).unwrap();
            est
        };

        let left = fit();
        let right = fit();

        assert_eq!(split_signature_bits(&left), split_signature_bits(&right));
        assert_eq!(
            left.members[0].validation_losses,
            right.members[0].validation_losses
        );
    }

    #[test]
    fn histogram_flow_bootstrap_matches_exact_root_mass_and_child_memberships() {
        let (x, y) = toy_data(320);
        let fit = |x_split_backend| {
            let mut est = FlowPartitionTree {
                n_rounds: 1,
                max_depth: 2,
                max_leaves: 4,
                row_subsampling_per_tree: Some(0.75),
                row_subsampling_per_tree_with_replacement: true,
                x_split_backend,
                x_max_bins: 10,
                seed: Some(23),
                validation_fraction: Some(0.0),
                early_stopping_rounds: None,
                ..Default::default()
            };
            est.fit_frames(&x, &y).unwrap();
            est
        };

        let exact = fit(XSplitBackend::Exact);
        let histogram = fit(XSplitBackend::Histogram);
        let exact_tree = &exact.members[0].layers[0].tree;
        let histogram_tree = &histogram.members[0].layers[0].tree;

        assert_eq!(exact_tree.root().w_xy, 240.0);
        assert_eq!(histogram_tree.root().w_xy, exact_tree.root().w_xy);
        assert_eq!(histogram_tree.root().w_x, exact_tree.root().w_x);

        let exact_split = exact_tree
            .split_history
            .iter()
            .find(|split| split.split_kind == SplitKind::XSplit)
            .expect("fixture must produce an exact X-split");
        let histogram_split = histogram_tree
            .split_history
            .iter()
            .find(|split| split.split_kind == SplitKind::XSplit)
            .expect("fixture must produce a histogram X-split");
        assert_eq!(histogram_split.col_name, exact_split.col_name);

        let child_memberships =
            |tree: &crate::tree::Tree, split: &crate::tree::SplitRecord| -> Vec<(bool, bool)> {
                let left_rule = tree.nodes[split.left_child_index]
                    .cell
                    .get_rule("x0")
                    .expect("X-split left child must constrain x0");
                let right_rule = tree.nodes[split.right_child_index]
                    .cell
                    .get_rule("x0")
                    .expect("X-split right child must constrain x0");
                (0..10)
                    .map(|value| {
                        let value = DynValue::Continuous(value as f64);
                        (
                            left_rule.contains(Some(&value)),
                            right_rule.contains(Some(&value)),
                        )
                    })
                    .collect()
            };

        assert_eq!(
            child_memberships(histogram_tree, histogram_split),
            child_memberships(exact_tree, exact_split)
        );
    }

    #[test]
    fn flow_layers_restrict_node_searches_to_their_sampled_columns() {
        let n = 128_usize;
        let x0: Vec<f64> = (0..n).map(|row| (row % 16) as f64).collect();
        let x1: Vec<f64> = (0..n).map(|row| ((row * 3 + 1) % 17) as f64).collect();
        let x2: Vec<f64> = (0..n).map(|row| ((row * 5 + 2) % 19) as f64).collect();
        let x3: Vec<f64> = (0..n).map(|row| ((row * 7 + 3) % 23) as f64).collect();
        let outcomes: Vec<f64> = (0..n)
            .map(|row| x0[row] + 0.4 * x1[row] + ((row * 11) % 7) as f64 * (0.1 + x0[row] / 32.0))
            .collect();
        let x = PTFrame::from_columns([
            ("x0", floats(x0)),
            ("x1", floats(x1)),
            ("x2", floats(x2)),
            ("x3", floats(x3)),
        ])
        .unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        for backend in [XSplitBackend::Exact, XSplitBackend::Histogram] {
            for quantized in [false, true] {
                let fit = || {
                    let mut estimator = FlowPartitionTree {
                        n_rounds: 3,
                        max_depth: 3,
                        max_leaves: 8,
                        col_subsample_per_tree: Some(0.25),
                        col_subsample_per_node: Some(0.5),
                        max_candidate_split_points: Some(1),
                        x_split_backend: backend,
                        x_max_bins: 8,
                        seed: Some(47),
                        ..Default::default()
                    };
                    if quantized {
                        estimator
                            .dtype_overrides
                            .insert("y".into(), LogicalDType::quantized_continuous(1.0).unwrap());
                    }
                    estimator.fit_frames(&x, &y).unwrap();
                    estimator
                };

                let first = fit();
                let second = fit();

                assert_eq!(split_signature_bits(&first), split_signature_bits(&second));
                assert!(first.members[0].layers.iter().any(|layer| {
                    layer
                        .tree
                        .split_history
                        .iter()
                        .any(|split| split.split_kind == SplitKind::XSplit)
                }));
                for layer in &first.members[0].layers {
                    let selected: std::collections::HashSet<_> = layer
                        .tree
                        .split_history
                        .iter()
                        .filter(|s| s.split_kind == SplitKind::XSplit)
                        .map(|s| &s.col_name)
                        .collect();
                    assert!(selected.len() <= 1);
                }
                assert!(first.members[0].layers.iter().all(|layer| {
                    layer
                        .tree
                        .split_history
                        .iter()
                        .all(|split| split.gain.is_finite())
                }));
            }
        }
    }

    #[test]
    fn split_budgets_default_to_none_and_reach_flow_layer_config() {
        let mut estimator = FlowPartitionTree::default();
        assert_eq!(estimator.max_x_splits, None);
        assert_eq!(estimator.max_y_splits, None);
        let defaults = estimator.layer_builder_config(Some(7), 0, 0.3);
        assert_eq!(defaults.max_x_splits, None);
        assert_eq!(defaults.max_y_splits, None);

        estimator.max_x_splits = Some(2);
        estimator.max_y_splits = Some(3);
        let configured = estimator.layer_builder_config(Some(7), 0, 0.3);
        assert_eq!(configured.max_x_splits, Some(2));
        assert_eq!(configured.max_y_splits, Some(3));
    }

    #[test]
    fn fitted_split_counts_report_and_respect_each_flow_layer_budget() {
        let (x, y) = toy_data(180);
        let mut estimator = FlowPartitionTree {
            n_rounds: 3,
            n_members: 2,
            max_depth: 6,
            max_leaves: 16,
            max_x_splits: Some(1),
            max_y_splits: Some(1),
            seed: Some(41),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();

        let counts = estimator.fitted_split_counts();
        assert_eq!(counts.len(), estimator.members.len());
        for (member_counts, member) in counts.iter().zip(&estimator.members) {
            assert_eq!(member_counts.len(), member.layers.len());
            assert!(
                member_counts
                    .iter()
                    .all(|&(x_splits, y_splits)| { x_splits <= 1 && y_splits <= 1 })
            );
        }
        assert!(counts.iter().flatten().any(|&(x, y)| x + y > 0));
    }

    #[test]
    fn fixed_seed_early_stopping_with_shared_setup_is_bit_deterministic() {
        let n = 240_usize;
        let x0: Vec<f64> = (0..n).map(|row| ((row * 37) % 97) as f64 / 96.0).collect();
        let x1: Vec<f64> = (0..n)
            .map(|row| ((row * 53 + 11) % 89) as f64 / 88.0)
            .collect();
        let y: Vec<f64> = x0
            .iter()
            .zip(&x1)
            .enumerate()
            .map(|(row, (&a, &b))| {
                let noise = ((row * 29) % 31) as f64 / 30.0 - 0.5;
                2.0 * a + 1.5 * b * b - 0.75 * b + noise * (0.2 + a)
            })
            .collect();
        let x = PTFrame::from_columns([("x0", floats(x0)), ("x1", floats(x1))]).unwrap();
        let y = PTFrame::from_columns([("y", floats(y))]).unwrap();
        let mut estimator = FlowPartitionTree {
            n_rounds: 30,
            n_members: 1,
            learning_rate: 0.8.into(),
            max_depth: 2,
            max_leaves: 4,
            min_samples_xy: 4.0,
            min_samples_x: 4.0,
            validation_fraction: Some(0.2),
            validation_criterion: ValidationCriterion::Nll,
            early_stopping_rounds: Some(3),
            seed: Some(41),
            ..Default::default()
        };

        let mut repeated = estimator.clone();
        estimator.fit_frames(&x, &y).unwrap();
        repeated.fit_frames(&x, &y).unwrap();

        assert!(!estimator.members[0].layers.is_empty());
        assert!(estimator.members[0].layers.len() <= estimator.n_rounds);
        assert!(
            estimator.members[0]
                .validation_losses
                .iter()
                .all(|loss| loss.is_finite())
        );
        assert_eq!(
            bincode::serialize(&estimator.members).unwrap(),
            bincode::serialize(&repeated.members).unwrap()
        );
        assert_eq!(estimator.base_cdf, repeated.base_cdf);

        // Keep the exact backend's prediction surface covered alongside the
        // fit-state determinism checks above. Two covariate points, each evaluated at
        // increasing outcomes, exercise real (non-endpoint) CDF values.
        let query = PTFrame::from_columns([
            ("x0", floats(vec![0.15, 0.15, 0.15, 0.85, 0.85, 0.85])),
            ("x1", floats(vec![0.25, 0.25, 0.25, 0.70, 0.70, 0.70])),
        ])
        .unwrap();
        let outcomes = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let cdf = estimator.predict_cdf(&query, &outcomes).unwrap();
        let base = estimator.continuous_base().unwrap();
        let terminal_maps = estimator.members[0]
            .terminal_maps(&NativeDataset::presorted(&query, &Default::default()).unwrap())
            .unwrap();
        for (row, ((&actual, map), &outcome)) in
            cdf.iter().zip(&terminal_maps).zip(&outcomes).enumerate()
        {
            let expected = map.eval(base.probability(outcome));
            assert!(
                (actual - expected).abs() < 1e-14,
                "row {row}: one-member prediction {actual} != terminal-map evaluation {expected}"
            );
        }
        assert!(cdf.iter().all(|&value| (0.0..=1.0).contains(&value)));
        assert!(cdf[0] <= cdf[1] && cdf[1] <= cdf[2]);
        assert!(cdf[3] <= cdf[4] && cdf[4] <= cdf[5]);
    }

    #[test]
    fn fit_produces_layers_and_base_cdf() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 5,
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();
        assert!(est.base_cdf.is_some());
        assert_eq!(est.member_layer_counts()[0], 5);
        assert_eq!(est.y_col.as_deref(), Some("y"));
    }

    #[test]
    fn fit_rejects_zero_rounds_with_validation_enabled() {
        let (x, y) = toy_data(100);
        let mut est = FlowPartitionTree {
            n_rounds: 0,
            validation_fraction: Some(0.2),
            ..Default::default()
        };

        let err = est.fit_frames(&x, &y).unwrap_err();

        assert!(err.to_string().contains("n_rounds must be at least 1"));
    }

    #[test]
    fn fit_rejects_empty_target_without_validation() {
        let x = PTFrame::from_columns([("x0", floats(Vec::<f64>::new()))]).unwrap();
        let y = PTFrame::from_columns([("y", floats(Vec::<f64>::new()))]).unwrap();
        let mut est = FlowPartitionTree::default();

        let err = est.fit_frames(&x, &y).unwrap_err();

        assert!(err.to_string().contains("target column must not be empty"));
    }

    #[test]
    fn fit_rejects_empty_target_before_validation_split() {
        let x = PTFrame::from_columns([("x0", floats(Vec::<f64>::new()))]).unwrap();
        let y = PTFrame::from_columns([("y", floats(Vec::<f64>::new()))]).unwrap();
        let mut est = FlowPartitionTree {
            validation_fraction: Some(0.2),
            ..Default::default()
        };

        let err = est.fit_frames(&x, &y).unwrap_err();

        assert!(err.to_string().contains("target column must not be empty"));
    }

    #[test]
    fn fit_rejects_invalid_sampling_fractions() {
        let (x, y) = toy_data(40);
        for (name, row_subsampling_per_tree, col_subsample_per_node) in [
            ("row_subsampling_per_tree", Some(0.0), None),
            ("row_subsampling_per_tree", Some(f64::NAN), None),
            ("col_subsample_per_node", None, Some(1.1)),
            ("col_subsample_per_node", None, Some(f64::INFINITY)),
        ] {
            let mut est = FlowPartitionTree {
                n_rounds: 1,
                row_subsampling_per_tree,
                col_subsample_per_node,
                ..Default::default()
            };
            let err = est.fit_frames(&x, &y).unwrap_err();
            assert!(err.to_string().contains(name), "unexpected error: {err:?}");
            assert!(
                err.to_string().contains("(0, 1]"),
                "unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn row_subsampling_per_tree_controls_each_layer_root_mass() {
        let (x, y) = toy_data(100);
        let mut est = FlowPartitionTree {
            n_rounds: 3,
            row_subsampling_per_tree: Some(0.4),
            row_subsampling_per_tree_with_replacement: false,
            seed: Some(7),
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        assert_eq!(est.member_layer_counts()[0], 3);
        for layer in &est.members[0].layers {
            assert_eq!(layer.tree.nodes[0].w_xy, 40.0);
        }
    }

    #[test]
    fn sampled_flow_fit_is_seed_deterministic() {
        let (x, y) = toy_data(120);
        let template = FlowPartitionTree {
            n_rounds: 4,
            row_subsampling_per_tree: Some(0.7),
            row_subsampling_per_tree_with_replacement: false,
            col_subsample_per_node: Some(1.0),
            seed: Some(31),
            ..Default::default()
        };
        let mut first = template.clone();
        let mut second = template;

        first.fit_frames(&x, &y).unwrap();
        second.fit_frames(&x, &y).unwrap();

        assert_eq!(
            first.member_layer_counts()[0],
            second.member_layer_counts()[0]
        );
        for (left, right) in first.members[0]
            .layers
            .iter()
            .zip(&second.members[0].layers)
        {
            assert_eq!(
                left.tree.split_history.len(),
                right.tree.split_history.len()
            );
            for (left_split, right_split) in left
                .tree
                .split_history
                .iter()
                .zip(&right.tree.split_history)
            {
                assert_eq!(left_split.col_name, right_split.col_name);
                assert_eq!(left_split.split_kind, right_split.split_kind);
                assert!((left_split.gain - right_split.gain).abs() < 1e-12);
            }
        }

        let query = x.slice(0, 20);
        let outcomes = vec![5.0; query.height()];
        assert_eq!(
            first.predict_cdf(&query, &outcomes).unwrap(),
            second.predict_cdf(&query, &outcomes).unwrap()
        );
    }

    #[test]
    fn validation_disabled_retains_all_rounds_and_no_losses() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 5,
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        assert_eq!(est.member_layer_counts()[0], 5);
        assert!(est.members[0].validation_losses.is_empty());
    }

    #[test]
    fn validation_without_patience_retains_all_rounds() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 5,
            max_depth: 0,
            max_leaves: 1,
            validation_fraction: Some(0.2),
            early_stopping_rounds: None,
            seed: Some(3),
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        assert_eq!(est.member_layer_counts()[0], 5);
        assert_eq!(est.members[0].validation_losses.len(), 5);
        assert!(est.members[0].validation_losses[0].abs() < 1e-12);
    }

    #[test]
    fn patience_fit_retains_the_lowest_loss_prefix() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 20,
            validation_fraction: Some(0.2),
            early_stopping_rounds: Some(2),
            seed: Some(9),
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        let losses = &est.members[0].validation_losses;
        assert!(est.member_layer_counts()[0] <= losses.len());
        assert!(!losses.is_empty());
        assert!(losses.iter().all(|loss| loss.is_finite()));
        let retained = losses[est.member_layer_counts()[0] - 1];
        let minimum = losses.iter().copied().fold(f64::INFINITY, f64::min);
        assert_eq!(retained, minimum);
    }

    #[test]
    fn validation_only_target_outlier_expands_the_base_cdf() {
        let n = 80;
        let validation_fraction = 0.25;
        let seed = Some(23);
        let (_, validation) = holdout_indices(n, 20, seed);
        let mut is_validation = vec![false; n];
        for &idx in &validation {
            is_validation[idx] = true;
        }

        let x =
            PTFrame::from_columns([("x0", floats((0..n).map(|i| i as f64).collect::<Vec<_>>()))])
                .unwrap();
        let outcomes: Vec<f64> = (0..n)
            .map(|i| {
                if is_validation[i] {
                    10_000.0
                } else {
                    (i % 7) as f64
                }
            })
            .collect();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        let mut est = FlowPartitionTree {
            n_rounds: 1,
            base_cdf_kind: BaseCdfKind::Marginal,
            validation_fraction: Some(validation_fraction),
            seed,
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        let Some(FlowOutcomeBase::Continuous(BaseCdf::Marginal { knots_y, .. })) =
            est.base_cdf.as_ref()
        else {
            panic!("expected marginal base CDF");
        };
        assert_eq!(*knots_y.last().unwrap(), 10_000.0);
        assert!(
            est.validation_losses()[0]
                .iter()
                .all(|loss| loss.is_finite()),
            "validation losses were {:?}",
            est.validation_losses()[0]
        );
    }

    #[test]
    fn validation_only_feature_signal_does_not_drive_training_splits() {
        let n = 80;
        let validation_fraction = 0.25;
        let seed = Some(31);
        let (_, validation) = holdout_indices(n, 20, seed);
        let mut is_validation = vec![false; n];
        for &idx in &validation {
            is_validation[idx] = true;
        }

        let signal: Vec<f64> = (0..n)
            .map(|i| if is_validation[i] { i as f64 } else { 0.0 })
            .collect();
        let outcomes: Vec<f64> = (0..n).map(|i| (i % 9) as f64).collect();
        let x = PTFrame::from_columns([("validation_only_signal", floats(signal))]).unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        for x_split_backend in [XSplitBackend::Exact, XSplitBackend::Histogram] {
            let mut est = FlowPartitionTree {
                n_rounds: 2,
                max_depth: 2,
                max_leaves: 4,
                validation_fraction: Some(validation_fraction),
                x_split_backend,
                x_max_bins: 16,
                seed,
                ..Default::default()
            };

            est.fit_frames(&x, &y).unwrap();

            let leaked = est.members[0].layers.iter().any(|layer| {
                layer
                    .tree
                    .split_history
                    .iter()
                    .any(|split| split.col_name == "validation_only_signal")
            });
            assert!(
                !leaked,
                "validation-only feature was used by a fitted {x_split_backend:?} layer"
            );
        }
    }

    #[test]
    fn validation_only_values_change_retained_histogram_boundaries() {
        let n = 96_usize;
        let n_validation = 24_usize;
        let validation_fraction = n_validation as f64 / n as f64;
        let seed = Some(53);
        let (_, validation) = holdout_indices(n, n_validation, seed);
        let mut is_validation = vec![false; n];
        for &row in &validation {
            is_validation[row] = true;
        }

        let x0: Vec<f64> = (0..n).map(|row| ((row * 7) % 31) as f64).collect();
        let x1: Vec<f64> = (0..n).map(|row| ((row * 11 + 3) % 29) as f64).collect();
        let x0_outlier: Vec<f64> = x0
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                if is_validation[row] {
                    10_000.0 + row as f64
                } else {
                    value
                }
            })
            .collect();
        let x1_outlier: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                if is_validation[row] {
                    -10_000.0 - row as f64
                } else {
                    value
                }
            })
            .collect();
        let outcomes: Vec<f64> = (0..n)
            .map(|row| x0[row] + 0.35 * x1[row] + ((row * 13) % 5) as f64 * 0.2)
            .collect();
        let reference_x = PTFrame::from_columns([("x0", floats(x0)), ("x1", floats(x1))]).unwrap();
        let outlier_x =
            PTFrame::from_columns([("x0", floats(x0_outlier)), ("x1", floats(x1_outlier))])
                .unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
        let fit = |features: &PTFrame| {
            let mut estimator = FlowPartitionTree {
                n_rounds: 1,
                max_depth: 4,
                max_leaves: 12,
                validation_fraction: Some(validation_fraction),
                x_split_backend: XSplitBackend::Histogram,
                x_max_bins: 4,
                seed,
                ..Default::default()
            };
            estimator.fit_frames(features, &y).unwrap();
            estimator
        };
        let boundaries = |estimator: &FlowPartitionTree| {
            estimator.members[0]
                .layers
                .iter()
                .enumerate()
                .flat_map(|(layer_index, layer)| {
                    layer
                        .tree
                        .split_history
                        .iter()
                        .filter(|split| split.split_kind == SplitKind::XSplit)
                        .map(move |split| {
                            let left = layer.tree.nodes[split.left_child_index]
                                .cell
                                .get_rule(&split.col_name)
                                .unwrap()
                                .as_any()
                                .downcast_ref::<crate::rules::ContinuousInterval>()
                                .unwrap();
                            let right = layer.tree.nodes[split.right_child_index]
                                .cell
                                .get_rule(&split.col_name)
                                .unwrap()
                                .as_any()
                                .downcast_ref::<crate::rules::ContinuousInterval>()
                                .unwrap();
                            assert_eq!(left.high.to_bits(), right.low.to_bits());
                            (
                                layer_index,
                                split.col_name.clone(),
                                left.high.to_bits(),
                                left.accept_none,
                                right.accept_none,
                            )
                        })
                })
                .collect::<Vec<_>>()
        };

        let reference = fit(&reference_x);
        let outlier = fit(&outlier_x);
        let reference_boundaries = boundaries(&reference);

        assert!(
            !reference_boundaries.is_empty(),
            "holdout fixture must retain at least one histogram X boundary"
        );
        assert_ne!(reference_boundaries, boundaries(&outlier));
    }

    #[test]
    fn categorical_validation_uses_training_fold_category_codes() {
        let n = 96;
        let n_validation = 24;
        let validation_fraction = n_validation as f64 / n as f64;
        let seed = Some(37);
        let (training, validation) = holdout_indices(n, n_validation, seed);

        let mut labels = vec!["a"; n];
        let mut outcomes = vec![0.0; n];
        for (position, &row) in training.iter().enumerate() {
            let category = position % 3;
            labels[row] = ["a", "b", "c"][category];
            outcomes[row] = 4.0 * category as f64 + (position % 2) as f64;
        }
        for (position, &row) in validation.iter().enumerate() {
            let category = 1 + position % 2;
            labels[row] = ["a", "b", "c"][category];
            outcomes[row] = 4.0 * category as f64 + (position % 2) as f64;
        }

        let x = PTFrame::from_columns([(
            "category",
            Arc::new(arrow_array::StringArray::from(labels)) as ArrayRef,
        )])
        .unwrap();
        let y = PTFrame::from_columns([("y", floats(outcomes.clone()))]).unwrap();
        let mut est = FlowPartitionTree {
            n_rounds: 1,
            learning_rate: 1.0.into(),
            leaf_smoothing_lambda: 1.0,
            max_depth: 6,
            validation_fraction: Some(validation_fraction),
            seed,
            ..Default::default()
        };

        est.fit_frames(&x, &y).unwrap();

        let x_train = take_rows(&x, &training).unwrap();
        let training_labels = NativeDataset::presorted(&x_train, &Default::default())
            .unwrap()
            .category_labels();
        let x_validation = take_rows(&x, &validation).unwrap();
        let aligned_validation_view =
            NativeDataset::prediction(&x_validation, &training_labels, &HashMap::new()).unwrap();
        let independently_coded_validation_view =
            NativeDataset::presorted(&x_validation, &Default::default()).unwrap();
        let base = est.continuous_base().unwrap();
        let u_validation: Vec<f64> = validation
            .iter()
            .map(|&row| base.forward(outcomes[row]))
            .collect();
        let layer = &est.members[0].layers[0];
        let aligned_loss = layer
            .damped_maps(&aligned_validation_view)
            .unwrap()
            .iter()
            .zip(&u_validation)
            .map(|(map, &u)| -map.slope(u).ln())
            .sum::<f64>()
            / u_validation.len() as f64;
        let independently_coded_loss = layer
            .damped_maps(&independently_coded_validation_view)
            .unwrap()
            .iter()
            .zip(&u_validation)
            .map(|(map, &u)| -map.slope(u).ln())
            .sum::<f64>()
            / u_validation.len() as f64;

        assert!(
            (aligned_loss - independently_coded_loss).abs() > 1e-6,
            "fixture did not expose shifted categorical routing"
        );
        assert!(
            (est.members[0].validation_losses[0] - aligned_loss).abs() < 1e-12,
            "validation loss used category codes independent of the training fold"
        );
    }

    #[test]
    fn refit_replaces_validation_history() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 4,
            validation_fraction: Some(0.2),
            seed: Some(5),
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();
        assert!(!est.members[0].validation_losses.is_empty());

        est.n_rounds = 2;
        est.validation_fraction = Some(0.0);
        est.early_stopping_rounds = None;
        est.fit_frames(&x, &y).unwrap();

        assert_eq!(est.member_layer_counts()[0], 2);
        assert!(est.members[0].validation_losses.is_empty());
    }

    #[test]
    fn t1_eta1_positive_smoothing_produces_valid_density() {
        // With positive smoothing, a full-rate layer must still produce a valid
        // density. We check the composed CDF is a valid, monotone map hitting 0
        // and 1, and the PDF integrates to ~1.
        let (x, y) = toy_data(300);
        let mut est = FlowPartitionTree {
            n_rounds: 1,
            learning_rate: 1.0.into(),
            leaf_smoothing_lambda: 1.0,
            base_cdf_kind: BaseCdfKind::Affine,
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();
        let grids = est.predict_density_grid(&x).unwrap();
        let dist = &grids[0];
        let mass: f64 = dist
            .pdf_segments()
            .iter()
            .map(|(d, lo, hi)| d * (hi - lo))
            .sum();
        assert!((mass - 1.0).abs() < 1e-6, "pdf integrates to {mass}");

        // The composed CDF must be a valid, monotone non-decreasing map into [0,1]
        // over a sorted grid of y at a fixed x.
        let ys: Vec<f64> = (0..=20).map(|i| i as f64 * 0.5).collect();
        let xq = PTFrame::from_columns([("x0", floats(vec![4.0_f64; ys.len()]))]).unwrap();
        let cdfs = est.predict_cdf(&xq, &ys).unwrap();
        let mut prev = f64::NEG_INFINITY;
        for &c in &cdfs {
            assert!((0.0..=1.0).contains(&c), "cdf {c} out of [0,1]");
            assert!(c + 1e-9 >= prev, "cdf not monotone: {c} < {prev}");
            prev = c;
        }
    }

    #[test]
    fn density_grid_cumulative_mass_matches_cdf_multilayer() {
        // Guards the multi-layer knot pullback: cumulative PDF mass up to y must
        // equal predict_cdf(x, y) (an independent forward pass). A reversed pullback
        // would still normalize to 1 but would NOT match the CDF here.
        let (x, y) = toy_data(300);
        let mut est = FlowPartitionTree {
            n_rounds: 6,
            learning_rate: 0.3.into(),
            seed: Some(4),
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();

        // Single query row.
        let xq = x.slice(0, 1);
        let dist = est.predict_density_grid(&xq).unwrap().remove(0);
        let mut segs = dist.pdf_segments(); // (density, low, high)
        segs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut cum = 0.0;
        for (d, lo, hi) in &segs {
            cum += d * (hi - lo);
            let cdf = est.predict_cdf(&xq, &[*hi]).unwrap()[0];
            assert!(
                (cum - cdf).abs() < 1e-6,
                "cum mass {cum} != cdf {cdf} at y={hi}; difference {}",
                (cum - cdf).abs(),
            );
        }
        // Sanity: total is ~1.
        assert!((cum - 1.0).abs() < 1e-6, "total mass {cum}");
    }

    #[test]
    #[should_panic(expected = "optimized density component is non-finite")]
    fn density_equivalence_rejects_nonfinite_optimized_component() {
        checked_density_component_difference(0, 0, 0, f64::NAN, 0.0);
    }

    #[test]
    #[should_panic(expected = "reference density component is non-finite")]
    fn density_equivalence_rejects_nonfinite_reference_component() {
        checked_density_component_difference(0, 0, 0, 0.0, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "density component difference is non-finite")]
    fn density_equivalence_rejects_nonfinite_difference() {
        checked_density_component_difference(0, 0, 0, f64::MAX, -f64::MAX);
    }

    #[test]
    fn density_equivalence_accepts_scale_appropriate_roundoff() {
        checked_density_component_difference(0, 0, 2, 640.0 + 5e-10, 640.0);
    }

    #[test]
    #[should_panic(expected = "exceeds combined tolerance")]
    fn density_equivalence_rejects_material_relative_error() {
        checked_density_component_difference(0, 0, 2, 640.0 + 1e-6, 640.0);
    }

    #[test]
    fn composed_density_segments_match_reference_for_24_layers() {
        let (x, y) = toy_data(300);
        // Single exhaustive member: the reference oracle dedups composed knots
        // with a 1e-12 tolerance, so randomized layers can produce
        // near-coincident knots the exact path keeps separate.
        let mut est = FlowPartitionTree {
            n_rounds: 24,
            n_members: 1,
            learning_rate: 0.3.into(),
            seed: Some(7),
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            base_cdf_kind: BaseCdfKind::Marginal,
            min_samples_xy: 1.0,
            min_samples_y: 0.0,
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();
        let query = x.slice(0, 20);

        let reference = est.predict_unit_density_segments_reference(&query).unwrap();
        let optimized = est.predict_unit_density_segments(&query).unwrap();

        assert_eq!(optimized.len(), reference.len());
        let mut worst = (0.0_f64, 0_usize, 0_usize, 0_usize, 0.0_f64, 0.0_f64);
        for (row, (actual_segments, expected_segments)) in
            optimized.iter().zip(&reference).enumerate()
        {
            assert_eq!(
                actual_segments.len(),
                expected_segments.len(),
                "segment count differs for row {row}"
            );
            for (segment, (actual, expected)) in
                actual_segments.iter().zip(expected_segments).enumerate()
            {
                for (component, (&actual_value, &expected_value)) in [actual.0, actual.1, actual.2]
                    .iter()
                    .zip([expected.0, expected.1, expected.2].iter())
                    .enumerate()
                {
                    let difference = checked_density_component_difference(
                        row,
                        segment,
                        component,
                        actual_value,
                        expected_value,
                    );
                    if difference > worst.0 {
                        worst = (
                            difference,
                            row,
                            segment,
                            component,
                            actual_value,
                            expected_value,
                        );
                    }
                }
            }
        }
        let worst_segment = optimized[worst.1][worst.2];
        let tolerance = density_equivalence_tolerance(worst.4, worst.5);
        assert!(
            worst.0 <= tolerance,
            "worst difference {} at row {}, segment {}, component {} (width {}): {} != {}; combined tolerance {}",
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            worst_segment.1 - worst_segment.0,
            worst.4,
            worst.5,
            tolerance
        );
    }

    #[test]
    fn cdf_and_quantile_are_inverse() {
        let (x, y) = toy_data(300);
        let mut est = FlowPartitionTree {
            n_rounds: 10,
            seed: Some(1),
            ..Default::default()
        };
        est.fit_frames(&x, &y).unwrap();
        // Query a few points.
        let xq = PTFrame::from_columns([("x0", floats(vec![2.0, 5.0, 8.0]))]).unwrap();
        let yq = vec![2.0, 5.5, 8.0];
        let cdfs = est.predict_cdf(&xq, &yq).unwrap();
        for &c in &cdfs {
            assert!((0.0..=1.0).contains(&c), "cdf {c} out of range");
        }
        // Quantile at the returned cdf recovers y (within grid tolerance).
        for (row, &c) in cdfs.iter().enumerate() {
            let q = est.predict_quantiles(&xq, &[c]).unwrap()[row][0];
            assert!((q - yq[row]).abs() < 2.0, "q={q} vs y={}", yq[row]);
        }
    }

    #[test]
    fn predict_returns_finite_mean_column() {
        let (x, y) = toy_data(200);
        let mut est = FlowPartitionTree {
            n_rounds: 8,
            ..Default::default()
        };
        let fitted = est.fit(&x, &y, None).unwrap();
        let out = fitted.predict(&x).unwrap();
        assert_eq!(out.width(), 1);
        let col = out
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_primitive::<arrow_array::types::Float64Type>();
        assert!(col.iter().map(Option::unwrap).all(|v| v.is_finite()));
    }

    #[test]
    fn seeded_val_split_is_deterministic() {
        // Two fits with the same seed and a validation split + early stopping
        // must produce byte-identical layers/validation losses: the seeded
        // shuffle split must not introduce nondeterminism.
        let (x, y) = toy_data(200);
        let mut est_a = FlowPartitionTree {
            n_rounds: 20,
            validation_fraction: Some(0.25),
            early_stopping_rounds: Some(3),
            seed: Some(42),
            ..Default::default()
        };
        let mut est_b = FlowPartitionTree {
            n_rounds: 20,
            validation_fraction: Some(0.25),
            early_stopping_rounds: Some(3),
            seed: Some(42),
            ..Default::default()
        };
        est_a.fit_frames(&x, &y).unwrap();
        est_b.fit_frames(&x, &y).unwrap();
        assert_eq!(
            est_a.member_layer_counts()[0],
            est_b.member_layer_counts()[0]
        );
        assert_eq!(
            est_a.members[0].validation_losses,
            est_b.members[0].validation_losses
        );

        let xq = x.slice(0, 10);
        let cdf_a = est_a.predict_cdf(&xq, &vec![5.0; 10]).unwrap();
        let cdf_b = est_b.predict_cdf(&xq, &vec![5.0; 10]).unwrap();
        assert_eq!(cdf_a, cdf_b);
    }
}
