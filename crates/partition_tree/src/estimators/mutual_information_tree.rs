use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use estimators::api::{Estimator, FitError, PredictError};
use polars::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conf::{TARGET_PREFIX, target_name};
use crate::dataset_view::{DatasetView, LogicalDType, PolarsDatasetView};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::target_join::{align_target_columns, join_targets};
use crate::loss::{BalancedLogLoss, LossFunc};
use crate::mutual_information::{
    CoordinateOrder, EmpiricalDistributions, MutualInformationBuilderConfig,
    MutualInformationTreeBuilder, ReferencePartitionSummary, TargetReference, fitted_reference,
    tree_leaf_density_ratios,
};
use crate::predict::{
    DensityRatioCell, DensityRatioNormalization, MeanVector, PiecewiseDensityRatioDistribution,
};
use crate::rule::DynRule;
use crate::rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};
use crate::serde::schema as schema_serde;
use crate::split_result::SplitRestrictions;
use crate::tree::{LeafInfo, Tree};

/// Serializable mutual-information partition-tree estimator.
#[derive(Serialize, Deserialize)]
pub struct BalancingPartitionTree {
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
    /// "conditional" normalizes each member for every X; "none" keeps raw leaf ratios.
    pub normalization: String,
    pub loss: Option<Box<dyn LossFunc>>,
    pub seed: Option<u64>,
    pub dtype_overrides: HashMap<String, LogicalDType>,
    pub tree: Option<Tree>,
    pub reference: Option<ReferencePartitionSummary>,
    pub empirical_mi: Option<f64>,
    #[serde(with = "schema_serde")]
    pub schema: Option<Schema>,
    pub cat_labels: Option<HashMap<String, Vec<String>>>,
    pub coordinate_order: Option<CoordinateOrder>,
    pub max_x_splits: Option<usize>,
    pub max_y_splits: Option<usize>,
    #[serde(default)]
    pub n_jobs: crate::parallelism::WorkerBudget,
    pub(crate) target_reference: Option<Arc<TargetReference>>,
}

impl BalancingPartitionTree {
    pub fn with_defaults() -> Self {
        let config = MutualInformationBuilderConfig::default();
        Self {
            n_jobs: Default::default(),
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
            loss: None,
            seed: config.seed,
            dtype_overrides: HashMap::new(),
            tree: None,
            reference: None,
            empirical_mi: None,
            schema: None,
            cat_labels: None,
            coordinate_order: None,
            target_reference: None,
        }
    }

    pub(crate) fn build_config(&self) -> MutualInformationBuilderConfig {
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
            seed: self.seed,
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
        self.normalization.parse::<DensityRatioNormalization>()?;
        self.build_config()
            .validate_with_loss(self.resolved_loss().as_ref())
    }

    fn fitted_parts(&self) -> Result<(&Tree, &ReferencePartitionSummary), PredictError> {
        match (&self.tree, &self.reference) {
            (Some(tree), Some(reference)) if reference.nodes.len() == tree.nodes.len() => {
                Ok((tree, reference))
            }
            (Some(tree), Some(reference)) => Err(PredictError::InvalidInput(format!(
                "fitted reference has {} nodes, expected {}",
                reference.nodes.len(),
                tree.nodes.len()
            ))),
            _ => Err(PredictError::NotFitted),
        }
    }

    pub(crate) fn prefix_targets(mut y: DataFrame) -> Result<DataFrame, String> {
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

    /// Materialize plain string columns as fixed-domain categorical columns.
    pub(crate) fn materialize_string_columns(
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

    pub(crate) fn training_dataset<'a>(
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

    pub(crate) fn prediction_dataset<'a>(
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

    pub(crate) fn validate_feature_columns(&self, x: &DataFrame) -> Result<(), PredictError> {
        let expected: HashSet<String> = self
            .fitted_parts()?
            .0
            .root()
            .cell
            .feature_rules()
            .map(|(name, _)| name.clone())
            .collect();
        Self::validate_exact_columns(x, &expected, "prediction feature")
    }

    pub(crate) fn validate_target_columns(&self, y: &DataFrame) -> Result<(), PredictError> {
        let expected: HashSet<String> = self
            .fitted_parts()?
            .0
            .target_schema()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        Self::validate_exact_columns(y, &expected, "prediction target")
    }

    pub(crate) fn validate_feature_schema(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<(), PredictError> {
        let tree = self.fitted_parts()?.0;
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

    pub(crate) fn validate_target_schema(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<(), PredictError> {
        for (column_name, expected) in self.fitted_parts()?.0.target_schema() {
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

    fn empirical_mutual_information(tree: &Tree) -> f64 {
        let root = tree.root();
        if root.w_xy <= 0.0 || root.w_x <= 0.0 || root.w_y <= 0.0 {
            return 0.0;
        }
        tree.leaf_nodes()
            .into_iter()
            .filter(|node| node.w_xy > 0.0 && node.w_x > 0.0 && node.w_y > 0.0)
            .map(|node| {
                let p_xy = node.w_xy / root.w_xy;
                let p_x = node.w_x / root.w_x;
                let p_y = node.w_y / root.w_y;
                p_xy * (p_xy / (p_x * p_y)).ln()
            })
            .sum()
    }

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
        let normalization = self
            .normalization
            .parse::<DensityRatioNormalization>()
            .map_err(PredictError::InvalidInput)?;
        self.normalized_members(x, normalization)
    }

    fn normalized_members(
        &self,
        x: &DataFrame,
        normalization: DensityRatioNormalization,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        let (tree, reference) = self.fitted_parts()?;
        self.validate_feature_columns(x)?;
        let dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&dataset)?;
        let matched_leaves = tree.predict_leaves_x(&dataset);

        matched_leaves
            .into_iter()
            .map(|leaves| {
                let ratios = tree_leaf_density_ratios(tree, reference, &leaves, normalization)?;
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
    }

    pub(crate) fn unknown_target_categories(
        &self,
        y: &DataFrame,
    ) -> Result<Vec<bool>, PredictError> {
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
            let laws = self.normalized_members(x, DensityRatioNormalization::Conditional)?;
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
            self.normalization
                .parse::<DensityRatioNormalization>()
                .map_err(PredictError::InvalidInput)?
        };
        let (tree, reference) = self.fitted_parts()?;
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
        let mut ratios = evaluate_tree_pair_ratios(
            tree,
            reference,
            &feature_dataset,
            &target_dataset,
            &unknown,
            normalization,
        )?;
        if conditional_law {
            fitted_reference(self.target_reference.as_ref())?.mask_unknown_atoms(
                &target_dataset,
                &unknown,
                &mut ratios,
            );
        }
        Ok(ratios)
    }

    pub fn mutual_information(&self) -> Result<f64, PredictError> {
        self.empirical_mi.ok_or(PredictError::NotFitted)
    }

    pub fn feature_importances(
        &self,
        normalize: bool,
    ) -> Result<HashMap<String, f64>, PredictError> {
        Ok(self.fitted_parts()?.0.feature_importances(normalize))
    }

    /// Leaf indices reachable by each row's **features alone**, for any target
    /// value — the set backing [`predict_proba`](Self::predict_proba).
    pub fn apply_x(&self, x: &DataFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_x_in_pool(x))
    }

    fn apply_x_in_pool(&self, x: &DataFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        let tree = self.fitted_parts()?.0;
        self.validate_feature_columns(x)?;
        let dataset = self.prediction_dataset(x)?;
        self.validate_feature_schema(&dataset)?;
        Ok(tree.predict_leaves_x(&dataset))
    }

    /// Leaf indices for each row's **joint (x, y)** position.
    ///
    /// `y` uses the fit-time column names and uses the configured target prefix here.
    /// Null values route through the rules' `accept_none` flag rather than
    /// widening the result.
    pub fn apply_xy(&self, x: &DataFrame, y: &DataFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(
        &self,
        x: &DataFrame,
        y: &DataFrame,
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        let tree = self.fitted_parts()?.0;
        self.validate_feature_columns(x)?;
        let required: Vec<String> = tree
            .target_schema()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let xy = join_targets(x, y, &required)?;
        let dataset = self.prediction_dataset(&xy)?;
        self.validate_feature_schema(&dataset)?;
        self.validate_target_schema(&dataset)?;
        Ok(tree.predict_leaves_xy(&dataset))
    }

    pub fn leaves_info(&self) -> Result<Vec<LeafInfo>, PredictError> {
        Ok(self.fitted_parts()?.0.leaf_info())
    }

    pub fn target_schema(&self) -> Result<Vec<(String, LogicalDType)>, PredictError> {
        Ok(self.fitted_parts()?.0.target_schema())
    }

    pub(crate) fn distributions_to_dataframe(
        &self,
        distributions: &[PiecewiseDensityRatioDistribution],
    ) -> Result<DataFrame, PredictError> {
        let target_schema = self.target_schema()?;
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

impl Default for BalancingPartitionTree {
    fn default() -> Self {
        Self::with_defaults()
    }
}

fn evaluate_tree_pair_ratios(
    tree: &Tree,
    reference: &ReferencePartitionSummary,
    feature_dataset: &dyn DatasetView,
    target_dataset: &dyn DatasetView,
    unknown: &[bool],
    normalization: DensityRatioNormalization,
) -> Result<Vec<f64>, PredictError> {
    if feature_dataset.n_rows() != target_dataset.n_rows()
        || unknown.len() != feature_dataset.n_rows()
    {
        return Err(PredictError::InvalidInput(
            "prepared prediction datasets have inconsistent row counts".to_string(),
        ));
    }
    let feature_columns = feature_dataset.feature_columns();
    let target_columns = target_dataset.target_columns();
    let routes = tree.split_routes(&feature_columns);
    let target_checks = tree.target_checks(&target_columns);
    (0..feature_dataset.n_rows())
        .map(|row_idx| {
            let contribution = crate::mutual_information::member_pair_contribution(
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
        .collect()
}

impl Estimator for BalancingPartitionTree {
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
        self.normalization
            .parse::<DensityRatioNormalization>()
            .map_err(FitError::InvalidInput)?;
        let loss = self.resolved_loss();
        self.build_config()
            .validate_with_loss(loss.as_ref())
            .map_err(FitError::InvalidInput)?;
        let weights = super::sample_weight_values(sample_weights, x.height())?;
        let y = Self::prefix_targets(y.clone()).map_err(FitError::InvalidInput)?;
        let xy = polars::functions::concat_df_horizontal(&[x.clone(), y], true)
            .map_err(|error| FitError::InvalidInput(error.to_string()))?;
        let xy = Self::materialize_string_columns(&xy, None).map_err(FitError::InvalidInput)?;
        let schema = xy.schema().as_ref().clone();
        let dataset = self.training_dataset(&xy, weights).map_err(|error| {
            FitError::InvalidInput(format!("Failed to build training data: {error}"))
        })?;
        let cat_labels = dataset.category_labels();
        let built = MutualInformationTreeBuilder {
            config: self.build_config(),
            loss,
            registry: Arc::new(DTypeRegistry::default()),
        }
        .build(&dataset)
        .map_err(FitError::InvalidInput)?;
        let root = built.tree.root();
        if [root.w_xy, root.w_x, root.w_y]
            .into_iter()
            .any(|mass| !mass.is_finite() || mass <= 0.0)
        {
            return Err(FitError::Numerical(
                "bootstrap sample has zero or non-finite effective mass".to_string(),
            ));
        }
        let reference = ReferencePartitionSummary::from_full_dataset(&built.tree, &dataset)
            .map_err(FitError::Numerical)?;
        let empirical_mi = Self::empirical_mutual_information(&built.tree);

        Ok(Self {
            n_jobs: self.n_jobs.clone(),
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
            loss: self.loss.as_ref().map(|loss| loss.clone_box()),
            seed: self.seed,
            dtype_overrides: self.dtype_overrides.clone(),
            tree: Some(built.tree),
            reference: Some(reference),
            empirical_mi: Some(empirical_mi),
            schema: Some(schema),
            cat_labels: Some(cat_labels),
            coordinate_order: Some(built.coordinate_order),
            target_reference: Some(Arc::new(TargetReference::empirical(&dataset))),
        })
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
    use polars::df;

    #[test]
    fn paired_tree_prediction_never_materializes_batch_leaf_lists() {
        let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
        let y = df!("t" => [0_i64, 1, 1, 0]).unwrap();
        let mut model = BalancingPartitionTree::with_defaults();
        model.max_leaves = Some(4);
        let fitted = model.fit(&x, &y, None).unwrap();
        let tree = fitted.tree.as_ref().unwrap();
        let reference = fitted.reference.as_ref().unwrap();
        let feature_dataset = fitted.prediction_dataset(&x).unwrap();
        let prefixed_y = BalancingPartitionTree::prefix_targets(y).unwrap();
        let target_dataset = fitted.prediction_dataset(&prefixed_y).unwrap();
        let unknown = vec![false; x.height()];

        let recorder = Tree::record_predict_leaves_x_calls(&feature_dataset);
        evaluate_tree_pair_ratios(
            tree,
            reference,
            &feature_dataset,
            &target_dataset,
            &unknown,
            DensityRatioNormalization::Conditional,
        )
        .unwrap();
        assert_eq!(recorder.count(), 0);
    }

    #[test]
    fn paired_tree_prediction_visits_each_feature_row_once() {
        let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
        let y = df!("t" => [0_i64, 1, 1, 0]).unwrap();
        let mut model = BalancingPartitionTree::with_defaults();
        model.max_leaves = Some(4);
        let fitted = model.fit(&x, &y, None).unwrap();
        let recorder = fitted
            .tree
            .as_ref()
            .unwrap()
            .record_visit_leaves_x_row_calls();

        fitted.predict_density_ratio(&x, &y).unwrap();

        assert_eq!(recorder.count(), x.height());
    }
}
