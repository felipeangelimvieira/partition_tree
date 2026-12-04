//! Bagged mutual-information partition trees sharing one empirical target reference.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(test)]
use std::cell::Cell;

use estimators::api::{Estimator, FitError, PredictError};
use polars::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conf::{TARGET_PREFIX, target_name};
use crate::dataset_view::{DatasetView, LogicalDType, PolarsDatasetView};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::target_join::{align_target_columns, join_targets};
use crate::loss::{BalancedLogLoss, LossFunc};
use crate::mutual_information::{
    CoordinateOrder, EmpiricalDistributions, ForestMean, MutualInformationBuilderConfig,
    MutualInformationCategoricalCache, MutualInformationHistogramCache,
    MutualInformationTreeBuilder, PairRatioContribution, PairRatioEnsemble,
    ReferencePartitionSummary, TargetReference, TargetRules, fitted_reference, intersect,
    member_pair_contribution, tree_leaf_density_ratios,
};
use crate::predict::{
    DensityRatioCell, DensityRatioNormalization, MeanVector, PiecewiseDensityRatioDistribution,
};
use crate::rule::DynRule;
use crate::rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};
use crate::serde::schema as schema_serde;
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

/// Serializable bagged ensemble of mutual-information partition trees.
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
    #[serde(default = "crate::x_split::default_optional_max_bins")]
    pub x_max_bins: Option<usize>,
    #[serde(default = "crate::x_split::default_optional_max_bins")]
    pub y_max_bins: Option<usize>,
    /// "conditional" normalizes members per X; "xy" normalizes final weights on training pairs.
    pub normalization: String,
    pub loss: Option<Box<dyn LossFunc>>,
    pub seed: Option<usize>,
    pub dtype_overrides: HashMap<String, LogicalDType>,
    pub trees: Option<Vec<Tree>>,
    pub references: Option<Vec<ReferencePartitionSummary>>,
    pub empirical_mi: Option<f64>,
    #[serde(with = "schema_serde")]
    pub schema: Option<Schema>,
    pub cat_labels: Option<HashMap<String, Vec<String>>>,
    pub coordinate_orders: Option<Vec<CoordinateOrder>>,
    /// Pointwise mean of member ratios: arithmetic, geometric, or harmonic.
    pub mean: String,
    pub(crate) target_reference: Option<Arc<TargetReference>>,
    pub(crate) xy_weight_mean: f64,
    pub max_x_splits: Option<usize>,
    pub max_y_splits: Option<usize>,
    #[serde(default)]
    pub n_jobs: crate::parallelism::WorkerBudget,
}

impl BalancingPartitionForest {
    pub fn with_defaults() -> Self {
        let config = MutualInformationBuilderConfig::default();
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

    fn build_config(&self) -> MutualInformationBuilderConfig {
        MutualInformationBuilderConfig {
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
                // MI cells are unbounded; see MutualInformationBuilderConfig.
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
            None => Box::new(BalancedLogLoss),
        }
    }

    /// Validate the current configuration without fitting.
    pub fn build_config_for_validation(&self) -> Result<(), String> {
        self.member_normalization()?;
        self.mean.parse::<ForestMean>()?;
        self.build_config()
            .validate_with_loss(self.resolved_loss().as_ref())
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
                "fitted mutual-information forest has no trees".to_string(),
            ));
        }
        if references.len() != trees.len() || coordinate_orders.len() != trees.len() {
            return Err(PredictError::InvalidInput(format!(
                "fitted mutual-information forest has {} trees, {} references, and {} coordinate orders",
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

    fn prefix_targets(mut y: DataFrame) -> Result<DataFrame, String> {
        let column_names: Vec<String> = y
            .get_column_names()
            .iter()
            .map(ToString::to_string)
            .collect();
        for column_name in column_names {
            if !column_name.starts_with(TARGET_PREFIX) {
                y.rename(&column_name, target_name(&column_name).into())
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(y)
    }

    fn materialize_string_columns(
        frame: &DataFrame,
        fitted_labels: Option<&HashMap<String, Vec<String>>>,
    ) -> Result<DataFrame, String> {
        let columns = frame
            .get_columns()
            .iter()
            .map(|column| {
                let fitted = fitted_labels.and_then(|labels| labels.get(column.name().as_str()));
                if column.dtype() != &DataType::String
                    && !(column.dtype() == &DataType::Null && fitted.is_some())
                {
                    return Ok(column.clone());
                }
                let series = column.as_materialized_series();
                let mut labels = fitted.cloned().unwrap_or_default();
                if column.dtype() == &DataType::String {
                    let values = series.str().map_err(|error| error.to_string())?;
                    labels.extend(values.into_iter().flatten().map(ToString::to_string));
                }
                labels = labels
                    .into_iter()
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                labels.sort();
                if labels.is_empty() {
                    return Err(format!(
                        "categorical column '{}' has no non-null labels",
                        column.name()
                    ));
                }
                let categories = FrozenCategories::new(labels.iter().map(String::as_str))
                    .map_err(|error| error.to_string())?;
                series
                    .cast(&DataType::from_frozen_categories(categories))
                    .map(Column::from)
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        DataFrame::new(columns).map_err(|error| error.to_string())
    }

    fn prediction_dataset<'a>(
        &'a self,
        frame: &'a DataFrame,
    ) -> Result<PolarsDatasetView, PredictError> {
        let labels = self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?;
        let frame = Self::materialize_string_columns(frame, Some(labels)).map_err(|error| {
            PredictError::InvalidInput(format!("Failed to build prediction data: {error}"))
        })?;
        let overrides: HashMap<String, LogicalDType> = self
            .dtype_overrides
            .iter()
            .filter(|(name, _)| frame.column(name.as_str()).is_ok())
            .map(|(name, dtype)| (name.clone(), *dtype))
            .collect();
        if overrides.is_empty() {
            Ok(PolarsDatasetView::with_category_labels(&frame, labels))
        } else {
            PolarsDatasetView::try_with_category_labels_and_dtype_overrides(
                &frame, labels, &overrides,
            )
            .map_err(|error| PredictError::InvalidInput(error.to_string()))
        }
    }

    pub(crate) fn rule_logical_dtype(rule: &dyn DynRule) -> Result<LogicalDType, PredictError> {
        if rule.as_any().downcast_ref::<ContinuousInterval>().is_some() {
            Ok(LogicalDType::Continuous)
        } else if rule.as_any().downcast_ref::<IntegerInterval>().is_some() {
            Ok(LogicalDType::Integer)
        } else if let Some(rule) = rule.as_any().downcast_ref::<QuantizedContinuousInterval>() {
            LogicalDType::quantized_continuous(rule.resolution).map_err(PredictError::InvalidInput)
        } else if rule.as_any().downcast_ref::<BelongsTo>().is_some() {
            Ok(LogicalDType::Categorical)
        } else {
            Err(PredictError::InvalidInput(format!(
                "unsupported fitted rule {rule:?}"
            )))
        }
    }

    fn validate_exact_columns(
        frame: &DataFrame,
        expected: &HashSet<String>,
        role: &str,
    ) -> Result<(), PredictError> {
        let actual: HashSet<String> = frame
            .get_column_names()
            .iter()
            .map(ToString::to_string)
            .collect();
        let mut missing: Vec<String> = expected.difference(&actual).cloned().collect();
        let mut unexpected: Vec<String> = actual.difference(expected).cloned().collect();
        missing.sort();
        unexpected.sort();
        if missing.is_empty() && unexpected.is_empty() {
            return Ok(());
        }
        Err(PredictError::InvalidInput(format!(
            "{role} columns do not match fitted schema; missing: [{}], unexpected: [{}]",
            missing.join(", "),
            unexpected.join(", ")
        )))
    }

    fn validate_feature_columns(&self, x: &DataFrame) -> Result<(), PredictError> {
        let expected: HashSet<String> = self.fitted_parts()?.0[0]
            .root()
            .cell
            .feature_rules()
            .map(|(name, _)| name.clone())
            .collect();
        Self::validate_exact_columns(x, &expected, "prediction feature")
    }

    fn validate_target_columns(&self, y: &DataFrame) -> Result<(), PredictError> {
        let expected: HashSet<String> = self.fitted_parts()?.0[0]
            .target_schema()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        Self::validate_exact_columns(y, &expected, "prediction target")
    }

    fn validate_feature_schema(&self, dataset: &dyn DatasetView) -> Result<(), PredictError> {
        let tree = &self.fitted_parts()?.0[0];
        for (column_name, rule) in tree.root().cell.feature_rules() {
            let expected = Self::rule_logical_dtype(rule)?;
            let actual = dataset.column(column_name).ok_or_else(|| {
                PredictError::InvalidInput(format!(
                    "missing prediction feature column '{column_name}'"
                ))
            })?;
            if actual.logical_dtype() != expected {
                return Err(PredictError::InvalidInput(format!(
                    "prediction feature '{column_name}' has logical dtype {:?}, expected {:?}",
                    actual.logical_dtype(),
                    expected
                )));
            }
        }
        Ok(())
    }

    fn validate_target_schema(&self, dataset: &dyn DatasetView) -> Result<(), PredictError> {
        for (column_name, expected) in self.fitted_parts()?.0[0].target_schema() {
            let actual = dataset.column(&column_name).ok_or_else(|| {
                PredictError::InvalidInput(format!(
                    "missing prediction target column '{column_name}'"
                ))
            })?;
            if actual.logical_dtype() != expected {
                return Err(PredictError::InvalidInput(format!(
                    "prediction target '{column_name}' has logical dtype {:?}, expected {:?}",
                    actual.logical_dtype(),
                    expected
                )));
            }
        }
        Ok(())
    }

    fn unknown_target_categories(&self, y: &DataFrame) -> Result<Vec<bool>, PredictError> {
        let labels = self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?;
        let mut unknown = vec![false; y.height()];
        for (column_name, known_labels) in labels
            .iter()
            .filter(|(column_name, _)| column_name.starts_with(TARGET_PREFIX))
        {
            let column = y.column(column_name).map_err(|_| {
                PredictError::InvalidInput(format!(
                    "missing prediction target column '{column_name}'"
                ))
            })?;
            let strings = column
                .as_materialized_series()
                .cast(&DataType::String)
                .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
            let strings = strings
                .str()
                .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
            let known: HashSet<&str> = known_labels.iter().map(String::as_str).collect();
            for (row_index, value) in strings.into_iter().enumerate() {
                if value.is_some_and(|value| !known.contains(value)) {
                    unknown[row_index] = true;
                }
            }
        }
        Ok(unknown)
    }

    fn training_dataset<'a>(
        &'a self,
        xy: &'a DataFrame,
        weights: Option<Vec<f64>>,
    ) -> Result<PolarsDatasetView, String> {
        match (weights, self.dtype_overrides.is_empty()) {
            (Some(weights), true) => Ok(PolarsDatasetView::with_weights(
                xy,
                Some(weights.clone()),
                Some(weights.clone()),
                Some(weights),
            )),
            (Some(weights), false) => PolarsDatasetView::try_with_weights_and_dtype_overrides(
                xy,
                weights,
                &self.dtype_overrides,
            ),
            (None, true) => Ok(PolarsDatasetView::new(xy)),
            (None, false) => PolarsDatasetView::try_with_dtype_overrides(xy, &self.dtype_overrides),
        }
    }

    /// Predict each member's density-ratio distribution for every row.
    pub fn predict_trees_proba(
        &self,
        x: &DataFrame,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_trees_proba_in_pool(x)
        })
    }

    fn predict_trees_proba_in_pool(
        &self,
        x: &DataFrame,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        let normalization = self
            .member_normalization()
            .map_err(PredictError::InvalidInput)?;
        self.normalized_members(x, normalization)
    }

    fn normalized_members(
        &self,
        x: &DataFrame,
        normalization: DensityRatioNormalization,
    ) -> Result<Vec<Vec<PiecewiseDensityRatioDistribution>>, PredictError> {
        let (trees, references, _) = self.fitted_parts()?;
        self.validate_feature_columns(x)?;
        let dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&dataset)?;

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
        x: &DataFrame,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.predict_proba_in_pool(x))
    }

    fn predict_proba_in_pool(
        &self,
        x: &DataFrame,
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
        x: &DataFrame,
        y: &DataFrame,
    ) -> Result<Vec<Vec<f64>>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.predict_trees_density_ratio_in_pool(x, y)
        })
    }

    fn predict_trees_density_ratio_in_pool(
        &self,
        x: &DataFrame,
        y: &DataFrame,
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
        self.validate_feature_columns(x)?;
        let feature_dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&feature_dataset)?;
        let targets = fitted_reference(self.target_reference.as_ref())?
            .columns
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        let y = align_target_columns(y, &targets)?;
        self.validate_target_columns(&y)?;
        let unknown = self.unknown_target_categories(&y)?;
        let target_dataset = self.prediction_dataset(&y)?;
        self.validate_target_schema(&target_dataset)?;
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
    pub fn predict_density(&self, x: &DataFrame, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.paired_ratios(x, y, true)
        })
    }

    pub fn predict_distribution(
        &self,
        x: &DataFrame,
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

    pub fn predict_density_ratio(
        &self,
        x: &DataFrame,
        y: &DataFrame,
    ) -> Result<Vec<f64>, PredictError> {
        self.n_jobs.install(PredictError::InvalidInput, || {
            self.paired_ratios(x, y, false)
        })
    }

    fn paired_ratios(
        &self,
        x: &DataFrame,
        y: &DataFrame,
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
        self.validate_feature_columns(x)?;
        let feature_dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&feature_dataset)?;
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
        self.validate_target_columns(&y)?;
        let mut unknown = self.unknown_target_categories(&y)?;
        for (unknown, outside) in unknown.iter_mut().zip(outside) {
            *unknown |= outside;
        }
        let target_dataset = self.prediction_dataset(&y)?;
        self.validate_target_schema(&target_dataset)?;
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
    pub fn apply_x(&self, x: &DataFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_x_in_pool(x))
    }

    fn apply_x_in_pool(&self, x: &DataFrame) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        self.validate_feature_columns(x)?;
        let dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&dataset)?;
        Ok(trees
            .par_iter()
            .map(|tree| tree.predict_leaves_x(&dataset))
            .collect())
    }

    /// Member-major, row-major leaf indices for each row's **joint (x, y)**
    /// position. See [`crate::BalancingPartitionTree::apply_xy`].
    pub fn apply_xy(
        &self,
        x: &DataFrame,
        y: &DataFrame,
    ) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(
        &self,
        x: &DataFrame,
        y: &DataFrame,
    ) -> Result<Vec<Vec<Vec<usize>>>, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        self.validate_feature_columns(x)?;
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
        self.validate_feature_schema(&dataset)?;
        self.validate_target_schema(&dataset)?;
        Ok(trees
            .par_iter()
            .map(|tree| tree.predict_leaves_xy(&dataset))
            .collect())
    }

    pub fn n_trees(&self) -> usize {
        self.trees.as_ref().map_or(0, Vec::len)
    }

    fn distributions_to_dataframe(
        &self,
        distributions: &[PiecewiseDensityRatioDistribution],
    ) -> Result<DataFrame, PredictError> {
        let (trees, _, _) = self.fitted_parts()?;
        let target_schema = trees[0].target_schema();
        let labels = self.cat_labels.as_ref().ok_or(PredictError::NotFitted)?;
        let means: Vec<MeanVector> = distributions
            .iter()
            .map(PiecewiseDensityRatioDistribution::mean_vector)
            .collect();
        let categorical: Vec<HashMap<String, Vec<f64>>> = distributions
            .iter()
            .map(PiecewiseDensityRatioDistribution::category_probabilities)
            .collect();
        let mut columns = Vec::with_capacity(target_schema.len());
        for (column_name, dtype) in target_schema {
            match dtype {
                LogicalDType::Continuous
                | LogicalDType::Integer
                | LogicalDType::QuantizedContinuous(_) => {
                    let values: Vec<f64> = means
                        .iter()
                        .map(|mean| {
                            mean.get(&column_name)
                                .and_then(|values| values.first())
                                .copied()
                                .unwrap_or(f64::NAN)
                        })
                        .collect();
                    columns.push(Column::new(column_name.clone().into(), values));
                }
                LogicalDType::Categorical => {
                    let domain = labels.get(&column_name).ok_or_else(|| {
                        PredictError::InvalidInput(format!(
                            "missing fitted labels for categorical target '{column_name}'"
                        ))
                    })?;
                    let values: Vec<String> = categorical
                        .iter()
                        .map(|probabilities| {
                            probabilities
                                .get(&column_name)
                                .and_then(|values| {
                                    values
                                        .iter()
                                        .enumerate()
                                        .max_by(|(_, left), (_, right)| left.total_cmp(right))
                                        .map(|(index, _)| index)
                                })
                                .and_then(|index| domain.get(index))
                                .cloned()
                                .unwrap_or_else(|| "unknown".to_string())
                        })
                        .collect();
                    columns.push(Column::new(column_name.clone().into(), values));
                }
            }
        }
        DataFrame::new(columns).map_err(|error| PredictError::InvalidInput(error.to_string()))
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
            "fitted mutual-information forest has no trees".to_string(),
        ));
    }
    if trees.len() != references.len() {
        return Err(PredictError::InvalidInput(format!(
            "fitted mutual-information forest has {} trees and {} references",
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

impl Estimator for BalancingPartitionForest {
    fn fit(
        &mut self,
        x: &DataFrame,
        y: &DataFrame,
        sample_weights: Option<&Float64Chunked>,
    ) -> Result<Self, FitError> {
        self.n_jobs.clone().install(FitError::InvalidInput, || {
            self._fit_impl(x, y, sample_weights)
        })
    }

    fn _fit_impl(
        &mut self,
        x: &DataFrame,
        y: &DataFrame,
        sample_weights: Option<&Float64Chunked>,
    ) -> Result<Self, FitError> {
        super::validate_feature_names(x)?;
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
            .validate_with_loss(loss.as_ref())
            .map_err(FitError::InvalidInput)?;

        let weights = super::sample_weight_values(sample_weights, x.height())?;
        let prefixed_y = Self::prefix_targets(y.clone()).map_err(FitError::InvalidInput)?;
        let xy = polars::functions::concat_df_horizontal(&[x.clone(), prefixed_y], true)
            .map_err(|error| FitError::InvalidInput(error.to_string()))?;
        let xy = Self::materialize_string_columns(&xy, None).map_err(FitError::InvalidInput)?;
        let schema = xy.schema().as_ref().clone();
        let dataset = self
            .training_dataset(&xy, weights.clone())
            .map_err(|error| {
                FitError::InvalidInput(format!("Failed to build training data: {error}"))
            })?;
        let cat_labels = dataset.category_labels();
        let config_template = self.build_config();
        let registry = Arc::new(DTypeRegistry::default());
        let base_seed = self.seed.unwrap_or(42);
        let histogram_cache =
            MutualInformationHistogramCache::fit(&dataset, self.x_max_bins, self.y_max_bins)
                .map_err(FitError::InvalidInput)?;
        let categorical_cache = MutualInformationCategoricalCache::fit(&dataset);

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
                    let built = MutualInformationTreeBuilder {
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
                let indices = IdxCa::from_vec(
                    PlSmallStr::from_static("positive_weight_rows"),
                    weights
                        .iter()
                        .enumerate()
                        .filter_map(|(index, weight)| (*weight > 0.0).then_some(index as IdxSize))
                        .collect(),
                );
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

    fn _predict_impl(&self, x: &DataFrame) -> Result<DataFrame, PredictError> {
        let distributions = self.predict_proba(x)?;
        let mut output = self.distributions_to_dataframe(&distributions)?;
        let names: Vec<String> = output
            .get_column_names()
            .iter()
            .map(|name| {
                name.as_str()
                    .strip_prefix(TARGET_PREFIX)
                    .unwrap_or(name.as_str())
                    .to_string()
            })
            .collect();
        output
            .set_column_names(&names)
            .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
        Ok(output)
    }
}

#[cfg(test)]
mod paired_prediction_tests {
    use super::*;
    use crate::tree::Tree;
    use polars::df;

    #[test]
    fn fit_time_mutual_information_uses_the_direct_forest_pair_evaluator() {
        reset_forest_pair_evaluator_calls();
        let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
        let y = df!("t" => [0_i64, 1, 1, 0]).unwrap();
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 2;
        forest.max_leaves = Some(4);
        let fitted = forest.fit(&x, &y, None).unwrap();

        assert!(fitted.mutual_information().unwrap().is_finite());
        assert!(forest_pair_evaluator_calls() > 0);
    }

    #[test]
    fn paired_forest_prediction_never_materializes_batch_leaf_lists() {
        let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
        let y = df!("t" => [0_i64, 1, 1, 0]).unwrap();
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 3;
        forest.max_leaves = Some(4);
        let fitted = forest.fit(&x, &y, None).unwrap();

        let trees = fitted.trees.as_ref().unwrap();
        let references = fitted.references.as_ref().unwrap();
        let feature_dataset = fitted.prediction_dataset(&x).unwrap();
        let prefixed_y = BalancingPartitionForest::prefix_targets(y).unwrap();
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
        let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
        let y = df!("t" => [0_i64, 1, 1, 0]).unwrap();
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
