//! Bagged balancing partition trees sharing one empirical target reference.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use std::cell::Cell;

use crate::PTFrame;
use crate::api::{EstimatorCapabilities, FitError, OutcomeForm, PredictError};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::balancing::{
    BalancingCategoricalCache, BalancingHistogramCache, BalancingTreeBuilder,
    BalancingTreeBuilderConfig, CoordinateOrder, EmpiricalDistributions, ForestMean,
    PairRatioContribution, PairRatioEnsemble, ReferencePartitionSummary, TargetReference,
    TargetRules, fitted_reference, intersect, member_pair_contribution, tree_leaf_density_ratios,
};

use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::target_join::{align_target_columns, join_targets};
use crate::loss::{LossFunc, SplitObjective};
use crate::predict::{
    DensityRatioCell, DensityRatioNormalization, PiecewiseDensityRatioDistribution,
};

use crate::split_result::SplitRestrictions;
use crate::tree::Tree;

#[cfg(test)]
thread_local! {
    static FOREST_PAIR_EVALUATOR_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
fn reset_forest_pair_evaluator_calls() {
    FOREST_PAIR_EVALUATOR_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn forest_pair_evaluator_calls() -> usize {
    FOREST_PAIR_EVALUATOR_CALLS.with(Cell::get)
}

/// Serializable bagged ensemble of balancing partition trees.
#[derive(Serialize, Deserialize)]
pub struct BalancingPartitionForest {
    pub n_estimators: usize,
    pub max_leaves: Option<usize>,
    pub max_exploration_rounds: usize,
    pub min_samples_xy: f64,
    pub min_samples_x: f64,
    pub min_samples_y: f64,
    pub min_samples_split: f64,
    pub min_gain: f64,
    pub max_depth: usize,
    pub row_subsampling_per_tree: Option<f64>,
    pub row_subsampling_per_tree_with_replacement: bool,
    pub col_subsample_per_node: Option<f64>,
    pub max_candidate_split_points: Option<usize>,
    pub x_max_bins: Option<usize>,
    pub y_max_bins: Option<usize>,
    /// "conditional" normalizes members per X; "xy" normalizes final weights on training pairs.
    pub normalization: String,
    /// Policy for choosing among admitted splits at a leaf.
    pub split_selection: crate::SplitSelection,
    /// Target measure used to order categorical splits and evaluate the objective.
    pub reference_measure: crate::ReferenceMeasure,
    pub loss: Option<Box<dyn LossFunc>>,
    pub seed: Option<usize>,
    pub dtype_overrides: HashMap<String, LogicalDType>,
    pub trees: Option<Vec<Tree>>,
    pub references: Option<Vec<ReferencePartitionSummary>>,
    pub empirical_mi: Option<f64>,
    pub schema: Option<Vec<(String, LogicalDType)>>,
    pub cat_labels: Option<HashMap<String, Vec<String>>>,
    pub coordinate_orders: Option<Vec<CoordinateOrder>>,
    /// Pointwise mean of member ratios: arithmetic, geometric, or harmonic.
    pub mean: String,
    pub(crate) target_reference: Option<Arc<TargetReference>>,
    pub(crate) xy_weight_mean: f64,
    pub max_x_splits: Option<usize>,
    pub max_y_splits: Option<usize>,
    pub n_jobs: crate::parallelism::WorkerBudget,
}

impl BalancingPartitionForest {
    pub fn with_defaults() -> Self {
        let config = BalancingTreeBuilderConfig::default();
        Self {
            n_jobs: Default::default(),
            n_estimators: 100,
            max_leaves: config.max_leaves,
            max_x_splits: config.max_x_splits,
            max_y_splits: config.max_y_splits,
            max_exploration_rounds: config.max_exploration_rounds,
            min_samples_xy: config.restrictions.min_samples_xy,
            min_samples_x: config.restrictions.min_samples_x,
            min_samples_y: config.restrictions.min_samples_y,
            min_samples_split: config.restrictions.min_samples_split,
            min_gain: config.restrictions.min_gain,
            max_depth: config.restrictions.max_depth,
            row_subsampling_per_tree: config.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: config
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: config.col_subsample_per_node,
            max_candidate_split_points: config.max_candidate_split_points,
            x_max_bins: config.x_max_bins,
            y_max_bins: config.y_max_bins,
            normalization: "conditional".into(),
            mean: "arithmetic".into(),
            target_reference: None,
            xy_weight_mean: 1.0,
            split_selection: Default::default(),
            reference_measure: crate::ReferenceMeasure::Empirical,
            loss: None,
            seed: Some(42),
            dtype_overrides: HashMap::new(),
            trees: None,
            references: None,
            empirical_mi: None,
            schema: None,
            cat_labels: None,
            coordinate_orders: None,
        }
    }

    fn build_config(&self) -> BalancingTreeBuilderConfig {
        BalancingTreeBuilderConfig {
            split_selection: self.split_selection,
            reference: self.reference_measure,
            max_leaves: self.max_leaves,
            max_x_splits: self.max_x_splits,
            max_y_splits: self.max_y_splits,
            max_exploration_rounds: self.max_exploration_rounds,
            restrictions: SplitRestrictions {
                min_samples_xy: self.min_samples_xy,
                min_samples_x: self.min_samples_x,
                min_samples_y: self.min_samples_y,
                min_gain: self.min_gain,
                max_depth: self.max_depth,
                min_samples_split: self.min_samples_split,
                // Balancing cells are unbounded; see BalancingTreeBuilderConfig.
                min_volume_fraction: 0.0,
            },
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points: self.max_candidate_split_points,
            x_max_bins: self.x_max_bins,
            y_max_bins: self.y_max_bins,
            seed: None,
        }
    }

    fn resolved_loss(&self) -> Box<dyn LossFunc> {
        match &self.loss {
            Some(loss) => loss.clone_box(),
            None => Box::new(SplitObjective::Nll),
        }
    }

    /// Validate the current configuration without fitting.
    pub fn build_config_for_validation(&self) -> Result<(), String> {
        self.member_normalization()?;
        self.mean.parse::<ForestMean>()?;
        self.build_config().validate()
    }

    fn member_normalization(&self) -> Result<DensityRatioNormalization, String> {
        match self.normalization.as_str() {
            "xy" => Ok(DensityRatioNormalization::None),
            value => value.parse().map_err(|_| {
                format!("Invalid normalization '{value}'. Supported: 'conditional', 'none', 'xy'.")
            }),
        }
    }

    fn fitted_parts(
        &self,
    ) -> Result<(&[Tree], &[ReferencePartitionSummary], &[CoordinateOrder]), PredictError> {
        let (Some(trees), Some(references), Some(coordinate_orders)) = (
            self.trees.as_deref(),
            self.references.as_deref(),
            self.coordinate_orders.as_deref(),
        ) else {
            return Err(PredictError::NotFitted);
        };
        if trees.is_empty() {
            return Err(PredictError::InvalidInput(
                "fitted balancing forest has no trees".to_string(),
            ));
        }
        if references.len() != trees.len() || coordinate_orders.len() != trees.len() {
            return Err(PredictError::InvalidInput(format!(
                "fitted balancing forest has {} trees, {} references, and {} coordinate orders",
                trees.len(),
                references.len(),
                coordinate_orders.len()
            )));
        }
        if let Some((index, (tree, reference))) = trees
            .iter()
            .zip(references)
            .enumerate()
            .find(|(_, (tree, reference))| tree.nodes.len() != reference.nodes.len())
        {
            return Err(PredictError::InvalidInput(format!(
                "fitted reference {index} has {} nodes, expected {}",
                reference.nodes.len(),
                tree.nodes.len()
            )));
        }
        Ok((trees, references, coordinate_orders))
    }

    fn prediction_dataset(&self, frame: &PTFrame) -> Result<NativeDataset, PredictError> {
        let labels = self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?;
        let dtypes = self
            .schema
            .as_ref()
            .ok_or(PredictError::NotFitted)?
            .iter()
            .cloned()
            .collect();
        NativeDataset::prediction(frame, labels, &dtypes).map_err(PredictError::InvalidInput)
    }

    /// Predict each member's density-ratio distribution for every row.
    pub fn predict_trees_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_trees_proba_in_pool(x)
        })
    }

    fn predict_trees_proba_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        let normalization = self
            .member_normalization()
            .map_err(PredictError::InvalidInput)?;
        self.normalized_members(x, normalization)
    }

    fn normalized_members(
        &self,
        x: &PTFrame,
        normalization: DensityRatioNormalization,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        let (trees, references, _) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let dataset = self.prediction_dataset(x)?;

        trees
            .par_iter()
            .zip(references.par_iter())
            .map(|(tree, reference)| {
                tree.predict_leaves_x(&dataset)
                    .into_iter()
                    .map(|leaves| {
                        let ratios =
                            tree_leaf_density_ratios(tree, reference, &leaves, normalization)?;
                        let cells = leaves
                            .into_iter()
                            .zip(ratios)
                            .map(|(leaf_index, ratio)| {
                                DensityRatioCell::from_ratio(
                                    tree.nodes[leaf_index]
                                        .cell
                                        .target_rules()
                                        .map(|(name, rule)| (name.clone(), rule.clone_box()))
                                        .collect(),
                                    ratio,
                                    reference.nodes[leaf_index].clone(),
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        PiecewiseDensityRatioDistribution::with_normalization(cells, normalization)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(PredictError::Numerical)
            })
            .collect()
    }

    /// Predict the pointwise mean of member density-ratio distributions for every row.
    pub fn predict_proba(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.predict_proba_in_pool(x))
    }

    fn predict_proba_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        let mean = self
            .mean
            .parse::<ForestMean>()
            .map_err(PredictError::InvalidInput)?;
        let per_tree = self.predict_trees_proba(x)?;
        (0..x.height())
            .map(|row_index| {
                let row: Vec<&PiecewiseDensityRatioDistribution> =
                    per_tree.iter().map(|tree| &tree[row_index]).collect();
                if mean == ForestMean::Arithmetic {
                    return PiecewiseDensityRatioDistribution::ensemble_with_normalization(
                        &row,
                        DensityRatioNormalization::None,
                    )
                    .map_err(PredictError::Numerical);
                }
                let reference = self
                    .target_reference
                    .as_ref()
                    .ok_or(PredictError::NotFitted)?;
                let mut regions = vec![(
                    self.fitted_parts()?.0[0]
                        .root()
                        .cell
                        .target_rules()
                        .map(|(name, rule)| (name.clone(), rule.clone_box()))
                        .collect::<TargetRules>(),
                    PairRatioEnsemble::new(row.len(), mean).map_err(PredictError::Numerical)?,
                )];
                for member in row {
                    let mut refined = Vec::new();
                    for (rules, ensemble) in regions {
                        for cell in member.cells() {
                            let mut intersection = TargetRules::new();
                            for (name, rule) in &cell.target_rules {
                                let Some(rule) = intersect(rules[name].as_ref(), rule.as_ref())?
                                else {
                                    break;
                                };
                                intersection.insert(name.clone(), rule);
                            }
                            if intersection.len() == rules.len() {
                                let mut accumulator = ensemble.clone();
                                accumulator
                                    .observe(PairRatioContribution {
                                        matched: true,
                                        ratio_sum: cell.normalized_ratio(),
                                    })
                                    .map_err(PredictError::Numerical)?;
                                refined.push((intersection, accumulator));
                            }
                        }
                    }
                    regions = refined;
                }
                let cells = regions
                    .into_iter()
                    .map(|(rules, ensemble)| {
                        let summary =
                            reference.summarize(&rules, self.cat_labels.as_ref().unwrap());
                        DensityRatioCell::from_ratio(rules, ensemble.finish()?, summary)
                    })
                    .collect::<Result<Vec<_>, String>>()
                    .map_err(PredictError::Numerical)?;
                PiecewiseDensityRatioDistribution::with_normalization(
                    cells,
                    DensityRatioNormalization::None,
                )
                .map_err(PredictError::Numerical)
            })
            .map(|distribution| {
                let distribution = distribution?;
                if self.normalization != "xy" {
                    return Ok(distribution);
                }
                let cells = distribution
                    .cells()
                    .iter()
                    .map(|cell| {
                        DensityRatioCell::from_ratio(
                            cell.target_rules.clone(),
                            cell.normalized_ratio() * self.xy_weight_mean,
                            cell.reference.clone(),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(PredictError::Numerical)?;
                PiecewiseDensityRatioDistribution::with_normalization(
                    cells,
                    DensityRatioNormalization::None,
                )
                .map_err(PredictError::Numerical)
            })
            .collect()
    }

    /// Evaluate every member's density ratio on aligned feature-target pairs.
    pub fn predict_trees_density_ratio(
        &self,
        x: &PTFrame,
        y: &PTFrame,
    ) -> Result<Vec<Vec<f64>>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_trees_density_ratio_in_pool(x, y)
        })
    }

    fn predict_trees_density_ratio_in_pool(
        &self,
        x: &PTFrame,
        y: &PTFrame,
    ) -> Result<Vec<Vec<f64>>, PredictError> {
        if x.height() != y.height() {
            return Err(PredictError::InvalidInput(format!(
                "X has {} rows but Y has {} rows",
                x.height(),
                y.height()
            )));
        }
        let normalization = self
            .member_normalization()
            .map_err(PredictError::InvalidInput)?;
        let (trees, references, _) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let feature_dataset = self.prediction_dataset(x)?;

        let targets = fitted_reference(self.target_reference.as_ref())?
            .columns
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        let y = align_target_columns(y, &targets)?;
        let target_dataset = self.prediction_dataset(&y)?;
        let unknown =
            crate::balancing::distribution::unknown_target_categories(&y, &target_dataset);

        evaluate_forest_member_pair_ratios(
            trees,
            references,
            &feature_dataset,
            &target_dataset,
            &unknown,
            normalization,
        )
    }

    /// Evaluate the ensemble density ratio on aligned feature-target pairs.
    /// Row-aligned conditional density relative to the fitted empirical marginal.
    /// The derivative is defined to be zero outside its observed joint support.
    pub fn predict_density(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.paired_ratios(x, y, true)
        })
    }

    pub fn predict_density_ratio(
        &self,
        x: &PTFrame,
        y: &PTFrame,
    ) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.paired_ratios(x, y, false)
        })
    }

    fn paired_ratios(
        &self,
        x: &PTFrame,
        y: &PTFrame,
        conditional_law: bool,
    ) -> Result<Vec<f64>, PredictError> {
        if x.height() != y.height() {
            return Err(PredictError::InvalidInput(format!(
                "X has {} rows but Y has {} rows",
                x.height(),
                y.height()
            )));
        }
        let normalization = if conditional_law {
            DensityRatioNormalization::Conditional
        } else {
            self.member_normalization()
                .map_err(PredictError::InvalidInput)?
        };
        let (trees, references, _) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let feature_dataset = self.prediction_dataset(x)?;

        let (y, outside) = if conditional_law {
            fitted_reference(self.target_reference.as_ref())?.query_frame(y, x.height(), false)?
        } else {
            {
                let targets = fitted_reference(self.target_reference.as_ref())?
                    .columns
                    .iter()
                    .map(|(name, _)| name.clone())
                    .collect::<Vec<_>>();
                (align_target_columns(y, &targets)?, Vec::new())
            }
        };
        let target_dataset = self.prediction_dataset(&y)?;
        let mut unknown =
            crate::balancing::distribution::unknown_target_categories(&y, &target_dataset);
        for (unknown, outside) in unknown.iter_mut().zip(outside) {
            *unknown |= outside;
        }

        let mut ratios = evaluate_forest_pair_ratios(
            trees,
            references,
            &feature_dataset,
            &target_dataset,
            &unknown,
            normalization,
            if conditional_law {
                ForestMean::Arithmetic
            } else {
                self.mean
                    .parse::<ForestMean>()
                    .map_err(PredictError::InvalidInput)?
            },
        )?;
        if conditional_law {
            fitted_reference(self.target_reference.as_ref())?.mask_unknown_atoms(
                &target_dataset,
                &unknown,
                &mut ratios,
            );
        } else if self.normalization == "xy" {
            for (ratio, unknown) in ratios.iter_mut().zip(unknown) {
                if !unknown {
                    *ratio *= self.xy_weight_mean;
                }
            }
        }
        Ok(ratios)
    }

    pub fn mutual_information(&self) -> Result<f64, PredictError> {
        self.empirical_mi.ok_or(PredictError::NotFitted)
    }

    /// Aggregate split gains across members.
    pub fn feature_importances(
        &self,
        normalize: bool,
    ) -> Result<HashMap<String, f64>, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        let mut importances = HashMap::new();
        for tree in trees {
            for (column, gain) in tree.feature_importances(false) {
                *importances.entry(column).or_insert(0.0) += gain;
            }
        }
        if normalize {
            let total = importances.values().sum::<f64>();
            if total > 0.0 {
                for gain in importances.values_mut() {
                    *gain /= total;
                }
            }
        }
        Ok(importances)
    }

    /// Member-major, row-major leaf indices reachable by each row's
    /// **features alone**, for any target value.
    pub fn apply_x(&self, x: &PTFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_x_in_pool(x))
    }

    fn apply_x_in_pool(&self, x: &PTFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let dataset = self.prediction_dataset(x)?;

        Ok(trees
            .par_iter()
            .map(|tree| tree.predict_leaves_x(&dataset))
            .collect())
    }

    /// Member-major, row-major leaf indices for each row's **joint (x, y)**
    /// position. See [`crate::BalancingPartitionTree::apply_xy`].
    pub fn apply_xy(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(
        &self,
        x: &PTFrame,
        y: &PTFrame,
    ) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let required: Vec<String> = trees
            .first()
            .map(|tree| {
                tree.target_schema()
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect()
            })
            .unwrap_or_default();
        let xy = join_targets(x, y, &required)?;
        let dataset = self.prediction_dataset(&xy)?;

        Ok(trees
            .par_iter()
            .map(|tree| tree.predict_leaves_xy(&dataset))
            .collect())
    }

    pub fn n_trees(&self) -> usize {
        self.trees.as_ref().map_or(0, Vec::len)
    }
}

impl Default for BalancingPartitionForest {
    fn default() -> Self {
        Self::with_defaults()
    }
}

fn validate_forest_pair_inputs(
    trees: &[Tree],
    references: &[ReferencePartitionSummary],
    feature_dataset: &dyn DatasetView,
    target_dataset: &dyn DatasetView,
    unknown: &[bool],
) -> Result<(), PredictError> {
    if trees.is_empty() {
        return Err(PredictError::InvalidInput(
            "fitted balancing forest has no trees".to_string(),
        ));
    }
    if trees.len() != references.len() {
        return Err(PredictError::InvalidInput(format!(
            "fitted balancing forest has {} trees and {} references",
            trees.len(),
            references.len()
        )));
    }
    if feature_dataset.n_rows() != target_dataset.n_rows()
        || unknown.len() != feature_dataset.n_rows()
    {
        return Err(PredictError::InvalidInput(
            "prepared prediction datasets have inconsistent row counts".to_string(),
        ));
    }
    for (index, (tree, reference)) in trees.iter().zip(references).enumerate() {
        if tree.nodes.len() != reference.nodes.len() {
            return Err(PredictError::InvalidInput(format!(
                "fitted reference {index} has {} nodes, expected {}",
                reference.nodes.len(),
                tree.nodes.len()
            )));
        }
    }
    Ok(())
}

pub(crate) fn evaluate_forest_member_pair_ratios(
    trees: &[Tree],
    references: &[ReferencePartitionSummary],
    feature_dataset: &dyn DatasetView,
    target_dataset: &dyn DatasetView,
    unknown: &[bool],
    normalization: DensityRatioNormalization,
) -> Result<Vec<Vec<f64>>, PredictError> {
    validate_forest_pair_inputs(trees, references, feature_dataset, target_dataset, unknown)?;
    let feature_columns = feature_dataset.feature_columns();
    let target_columns = target_dataset.target_columns();

    trees
        .par_iter()
        .zip(references.par_iter())
        .map(|(tree, reference)| {
            let routes = tree.split_routes(&feature_columns);
            let target_checks = tree.target_checks(&target_columns);
            (0..feature_dataset.n_rows())
                .map(|row_idx| {
                    let contribution = member_pair_contribution(
                        tree,
                        reference,
                        &routes,
                        &target_checks,
                        row_idx,
                        normalization,
                    )
                    .map_err(PredictError::Numerical)?;
                    if unknown[row_idx] || !contribution.matched {
                        Ok(1.0)
                    } else {
                        Ok(contribution.ratio_sum)
                    }
                })
                .collect::<Result<Vec<_>, PredictError>>()
        })
        .collect()
}

pub(crate) fn evaluate_forest_pair_ratios(
    trees: &[Tree],
    references: &[ReferencePartitionSummary],
    feature_dataset: &dyn DatasetView,
    target_dataset: &dyn DatasetView,
    unknown: &[bool],
    normalization: DensityRatioNormalization,
    mean: ForestMean,
) -> Result<Vec<f64>, PredictError> {
    #[cfg(test)]
    FOREST_PAIR_EVALUATOR_CALLS.with(|calls| calls.set(calls.get() + 1));

    validate_forest_pair_inputs(trees, references, feature_dataset, target_dataset, unknown)?;
    let feature_columns = feature_dataset.feature_columns();
    let target_columns = target_dataset.target_columns();
    let lookups: Vec<_> = trees
        .iter()
        .map(|tree| {
            (
                tree.split_routes(&feature_columns),
                tree.target_checks(&target_columns),
            )
        })
        .collect();

    (0..feature_dataset.n_rows())
        .into_par_iter()
        .map(|row_idx| {
            let mut ensemble =
                PairRatioEnsemble::new(trees.len(), mean).map_err(PredictError::Numerical)?;
            for ((tree, reference), (routes, target_checks)) in
                trees.iter().zip(references).zip(&lookups)
            {
                let contribution = member_pair_contribution(
                    tree,
                    reference,
                    routes,
                    target_checks,
                    row_idx,
                    normalization,
                )
                .map_err(PredictError::Numerical)?;
                ensemble
                    .observe(contribution)
                    .map_err(PredictError::Numerical)?;
            }
            let result = ensemble.finish().map_err(PredictError::Numerical)?;
            if unknown[row_idx] {
                // Unseen target level: outside the support, assume independence.
                Ok(1.0)
            } else {
                Ok(result)
            }
        })
        .collect()
}

impl crate::PredictDistribution for BalancingPartitionForest {
    fn predict_distribution(
        &self,
        x: &PTFrame,
    ) -> Result<crate::ConditionalDistributions, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.fitted_parts()?;
            let table = fitted_reference(self.target_reference.as_ref())?;
            let members = self.normalized_members(x, DensityRatioNormalization::Conditional)?;
            let laws = (0..x.height())
                .map(|row| {
                    let laws: Vec<_> = members.iter().map(|member| &member[row]).collect();
                    PiecewiseDensityRatioDistribution::ensemble(&laws)
                        .map_err(PredictError::Numerical)
                })
                .collect::<Result<_, _>>()?;
            Ok(crate::ConditionalDistributions::from_batch(
                EmpiricalDistributions::new(
                    table.clone(),
                    self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?,
                    laws,
                    self.n_jobs.clone(),
                ),
            ))
        })
    }
}

impl EstimatorCapabilities for BalancingPartitionForest {
    const NAME: &'static str = "BalancingPartitionForest";
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm] =
        &[OutcomeForm::Point, OutcomeForm::QuantizedInterval];
}

impl BalancingPartitionForest {
    pub fn fit(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<Self, FitError> {
        Self::validate_outcomes(y)?;
        self.n_jobs
            .install(FitError::InvalidInput, || self.fit_in_pool(x, y, weights))
    }

    pub fn predict(&self, x: &PTFrame) -> Result<PTFrame, PredictError> {
        let distributions = self.predict_proba(x)?;
        let labels = self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?;
        let targets = self.fitted_parts()?.0[0].target_schema();
        crate::balancing::distribution::point_predictions(&distributions, &targets, labels)
    }
}

impl BalancingPartitionForest {
    fn fit_in_pool(
        &self,
        x: &PTFrame,
        y: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<Self, FitError> {
        if x.height() != y.height() {
            return Err(FitError::InvalidInput(format!(
                "X has {} rows but Y has {} rows",
                x.height(),
                y.height()
            )));
        }
        if self.n_estimators == 0 {
            return Err(FitError::InvalidInput(
                "n_estimators must be positive".to_string(),
            ));
        }
        self.member_normalization()
            .map_err(FitError::InvalidInput)?;
        self.mean
            .parse::<ForestMean>()
            .map_err(FitError::InvalidInput)?;
        let loss = self.resolved_loss();
        self.build_config()
            .validate()
            .map_err(FitError::InvalidInput)?;

        let dataset = NativeDataset::training(x, y, weights, &self.dtype_overrides)
            .map_err(FitError::InvalidInput)?;
        let schema = dataset
            .columns()
            .iter()
            .map(|col| (col.name().to_owned(), col.logical_dtype()))
            .collect();
        let cat_labels = dataset.category_labels();
        let config_template = self.build_config();
        let registry = Arc::new(DTypeRegistry::default());
        let base_seed = self.seed.unwrap_or(42);
        let histogram_cache =
            BalancingHistogramCache::fit(&dataset, self.x_max_bins, self.y_max_bins)
                .map_err(FitError::InvalidInput)?;
        let categorical_cache = BalancingCategoricalCache::fit(&dataset);

        let built_members: Vec<(Tree, ReferencePartitionSummary, CoordinateOrder)> =
            (0..self.n_estimators)
                .into_par_iter()
                .map(|member_index| {
                    let seed = base_seed.checked_add(member_index).ok_or_else(|| {
                        FitError::InvalidInput("member seed overflowed usize".to_string())
                    })?;
                    let seed = u64::try_from(seed).map_err(|_| {
                        FitError::InvalidInput("member seed does not fit in u64".to_string())
                    })?;
                    let mut config = config_template.clone();
                    config.seed = Some(seed);
                    let built = BalancingTreeBuilder {
                        config,
                        loss: loss.clone_box(),
                        registry: Arc::clone(&registry),
                    }
                    .build_with_caches(&dataset, &histogram_cache, &categorical_cache)
                    .map_err(FitError::InvalidInput)?;
                    let root = built.tree.root();
                    if [root.w_xy, root.w_x, root.w_y]
                        .into_iter()
                        .any(|mass| !mass.is_finite() || mass <= 0.0)
                    {
                        return Err(FitError::Numerical(format!(
                            "bootstrap sample for member {member_index} has zero or non-finite effective mass"
                        )));
                    }
                    let reference =
                        ReferencePartitionSummary::from_full_dataset(&built.tree, &dataset)
                            .map_err(FitError::Numerical)?;
                    Ok((built.tree, reference, built.coordinate_order))
                })
                .collect::<Result<_, FitError>>()?;

        let mut trees = Vec::with_capacity(built_members.len());
        let mut references = Vec::with_capacity(built_members.len());
        let mut coordinate_orders = Vec::with_capacity(built_members.len());
        for (tree, reference, coordinate_order) in built_members {
            trees.push(tree);
            references.push(reference);
            coordinate_orders.push(coordinate_order);
        }

        let mut fitted = Self {
            n_jobs: self.n_jobs.clone(),
            n_estimators: self.n_estimators,
            max_leaves: self.max_leaves,
            max_x_splits: self.max_x_splits,
            max_y_splits: self.max_y_splits,
            max_exploration_rounds: self.max_exploration_rounds,
            min_samples_xy: self.min_samples_xy,
            min_samples_x: self.min_samples_x,
            min_samples_y: self.min_samples_y,
            min_samples_split: self.min_samples_split,
            min_gain: self.min_gain,
            max_depth: self.max_depth,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points: self.max_candidate_split_points,
            x_max_bins: self.x_max_bins,
            y_max_bins: self.y_max_bins,
            normalization: self.normalization.clone(),
            mean: self.mean.clone(),
            xy_weight_mean: 1.0,
            target_reference: Some(Arc::new(TargetReference::empirical(&dataset))),
            split_selection: self.split_selection,
            reference_measure: self.reference_measure,
            loss: self.loss.as_ref().map(|loss| loss.clone_box()),
            seed: self.seed,
            dtype_overrides: self.dtype_overrides.clone(),
            trees: Some(trees),
            references: Some(references),
            empirical_mi: None,
            schema: Some(schema),
            cat_labels: Some(cat_labels),
            coordinate_orders: Some(coordinate_orders),
        };
        let (mi_x, mi_y) = match weights.as_ref() {
            Some(weights) => {
                let indices = weights
                    .iter()
                    .enumerate()
                    .filter_map(|(i, weight)| (*weight > 0.0).then_some(i))
                    .collect::<Vec<_>>();
                (
                    x.take(&indices)
                        .map_err(|error| FitError::InvalidInput(error.to_string()))?,
                    y.take(&indices)
                        .map_err(|error| FitError::InvalidInput(error.to_string()))?,
                )
            }
            None => (x.clone(), y.clone()),
        };
        let mut ratios = fitted
            .predict_density_ratio(&mi_x, &mi_y)
            .map_err(|error| FitError::Numerical(error.to_string()))?;
        if ratios
            .iter()
            .any(|ratio| !ratio.is_finite() || *ratio < 0.0)
        {
            return Err(FitError::Numerical(
                "ensemble density ratio on training pairs must be nonnegative and finite"
                    .to_string(),
            ));
        }
        if self.normalization == "xy" {
            let total_weight = weights
                .as_ref()
                .map_or(ratios.len() as f64, |w| w.iter().sum());
            let weight_mean = match weights.as_ref() {
                Some(weights) => ratios
                    .iter()
                    .zip(weights.iter().filter(|weight| **weight > 0.0))
                    .map(|(ratio, weight)| (weight / total_weight) / ratio)
                    .sum::<f64>(),
                None => ratios
                    .iter()
                    .map(|ratio| (1.0 / total_weight) / ratio)
                    .sum(),
            };
            if !weight_mean.is_finite() || weight_mean <= 0.0 {
                return Err(FitError::Numerical(
                    "XY normalization requires a positive finite mean inverse density ratio on training pairs".into(),
                ));
            }
            fitted.xy_weight_mean = weight_mean;
            for ratio in &mut ratios {
                *ratio *= weight_mean;
            }
        }
        let (weighted_log_sum, total_weight) = match weights {
            Some(weights) => (
                ratios
                    .iter()
                    .zip(weights.iter().filter(|weight| **weight > 0.0))
                    .map(|(ratio, weight)| weight * ratio.ln())
                    .sum::<f64>(),
                weights.iter().sum::<f64>(),
            ),
            None => (
                ratios.iter().map(|ratio| ratio.ln()).sum::<f64>(),
                ratios.len() as f64,
            ),
        };
        fitted.empirical_mi = Some(weighted_log_sum / total_weight);
        Ok(fitted)
    }
}

#[cfg(test)]
mod paired_prediction_tests {
    use super::*;
    use crate::conf::target_name;
    use crate::tree::Tree;
    use arrow_array::record_batch;

    #[test]
    fn fit_time_mutual_information_uses_the_direct_forest_pair_evaluator() {
        reset_forest_pair_evaluator_calls();
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 2;
        forest.max_leaves = Some(4);
        let fitted = forest.fit(&x, &y, None).unwrap();

        assert!(fitted.mutual_information().unwrap().is_finite());
        assert!(forest_pair_evaluator_calls() > 0);
    }

    #[test]
    fn paired_forest_prediction_never_materializes_batch_leaf_lists() {
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 3;
        forest.max_leaves = Some(4);
        let fitted = forest.fit(&x, &y, None).unwrap();

        let trees = fitted.trees.as_ref().unwrap();
        let references = fitted.references.as_ref().unwrap();
        let feature_dataset = fitted.prediction_dataset(&x).unwrap();
        let prefixed_y = align_target_columns(&y, &[target_name("t")]).unwrap();
        let target_dataset = fitted.prediction_dataset(&prefixed_y).unwrap();
        let unknown = vec![false; x.height()];

        let recorder = Tree::record_predict_leaves_x_calls(&feature_dataset);
        evaluate_forest_member_pair_ratios(
            trees,
            references,
            &feature_dataset,
            &target_dataset,
            &unknown,
            DensityRatioNormalization::Conditional,
        )
        .unwrap();
        evaluate_forest_pair_ratios(
            trees,
            references,
            &feature_dataset,
            &target_dataset,
            &unknown,
            DensityRatioNormalization::Conditional,
            ForestMean::Arithmetic,
        )
        .unwrap();
        assert_eq!(recorder.count(), 0);
    }

    #[test]
    fn paired_forest_prediction_visits_each_member_feature_row_once() {
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 3;
        forest.max_leaves = Some(4);
        let fitted = forest.fit(&x, &y, None).unwrap();
        let recorders = fitted
            .trees
            .as_ref()
            .unwrap()
            .iter()
            .map(Tree::record_visit_leaves_x_row_calls)
            .collect::<Vec<_>>();

        fitted.predict_density_ratio(&x, &y).unwrap();

        assert!(
            recorders
                .iter()
                .all(|recorder| recorder.count() == x.height())
        );
    }
}
