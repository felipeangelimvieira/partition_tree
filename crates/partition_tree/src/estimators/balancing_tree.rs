use std::collections::HashMap;
use std::sync::Arc;

use crate::PTFrame;
use crate::api::{EstimatorCapabilities, FitError, OutcomeForm, PredictError};
use serde::{Deserialize, Serialize};

use crate::balancing::{
    BalancingTreeBuilder, BalancingTreeBuilderConfig, CoordinateOrder, EmpiricalDistributions,
    ReferencePartitionSummary, TargetReference, fitted_reference, tree_leaf_density_ratios,
};

use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::dtype_plugin::DTypeRegistry;
use crate::estimators::target_join::{align_target_columns, join_targets};
use crate::loss::{LossFunc, SplitObjective};
use crate::predict::{
    DensityRatioCell, DensityRatioNormalization, PiecewiseDensityRatioDistribution,
};

use crate::split_result::SplitRestrictions;
use crate::tree::{LeafInfo, Tree};

/// Serializable balancing partition-tree estimator.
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
    pub x_max_bins: Option<usize>,
    pub y_max_bins: Option<usize>,
    /// "conditional" normalizes each member for every X; "none" keeps raw leaf ratios.
    pub normalization: String,
    /// Policy for choosing among admitted splits at a leaf.
    pub split_selection: crate::SplitSelection,
    /// Target measure used to order categorical splits and evaluate the objective.
    pub reference_measure: crate::ReferenceMeasure,
    pub loss: Option<Box<dyn LossFunc>>,
    pub seed: Option<u64>,
    pub dtype_overrides: HashMap<String, LogicalDType>,
    pub tree: Option<Tree>,
    pub reference: Option<ReferencePartitionSummary>,
    pub empirical_mi: Option<f64>,
    pub schema: Option<Vec<(String, LogicalDType)>>,
    pub cat_labels: Option<HashMap<String, Vec<String>>>,
    pub coordinate_order: Option<CoordinateOrder>,
    pub max_x_splits: Option<usize>,
    pub max_y_splits: Option<usize>,
    pub n_jobs: crate::parallelism::WorkerBudget,
    pub(crate) target_reference: Option<Arc<TargetReference>>,
}

impl BalancingPartitionTree {
    pub fn with_defaults() -> Self {
        let config = BalancingTreeBuilderConfig::default();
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
            split_selection: Default::default(),
            reference_measure: crate::ReferenceMeasure::Empirical,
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

    pub(crate) fn build_config(&self) -> BalancingTreeBuilderConfig {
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
            seed: self.seed,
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
        self.normalization.parse::<DensityRatioNormalization>()?;
        self.build_config().validate()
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
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.predict_proba_in_pool(x))
    }

    fn predict_proba_in_pool(
        &self,
        x: &PTFrame,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        let normalization = self
            .normalization
            .parse::<DensityRatioNormalization>()
            .map_err(PredictError::InvalidInput)?;
        self.normalized_members(x, normalization)
    }

    fn normalized_members(
        &self,
        x: &PTFrame,
        normalization: DensityRatioNormalization,
    ) -> Result<Vec<PiecewiseDensityRatioDistribution>, PredictError> {
        let (tree, reference) = self.fitted_parts()?;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let dataset = self.prediction_dataset(x)?;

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
            self.normalization
                .parse::<DensityRatioNormalization>()
                .map_err(PredictError::InvalidInput)?
        };
        let (tree, reference) = self.fitted_parts()?;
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
    pub fn apply_x(&self, x: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_x_in_pool(x))
    }

    fn apply_x_in_pool(&self, x: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        let tree = self.fitted_parts()?.0;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let dataset = self.prediction_dataset(x)?;

        Ok(tree.predict_leaves_x(&dataset))
    }

    /// Leaf indices for each row's **joint (x, y)** position.
    ///
    /// `y` uses the fit-time column names and uses the configured target prefix here.
    /// Null values route through the rules' `accept_none` flag rather than
    /// widening the result.
    pub fn apply_xy(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        self.n_jobs
            .install(PredictError::InvalidInput, || self.apply_xy_in_pool(x, y))
    }

    fn apply_xy_in_pool(&self, x: &PTFrame, y: &PTFrame) -> Result<Vec<Vec<usize>>, PredictError> {
        let tree = self.fitted_parts()?.0;
        crate::balancing::validate_feature_columns(x, self.schema.as_deref())?;
        let required: Vec<String> = tree
            .target_schema()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let xy = join_targets(x, y, &required)?;
        let dataset = self.prediction_dataset(&xy)?;

        Ok(tree.predict_leaves_xy(&dataset))
    }

    pub fn leaves_info(&self) -> Result<Vec<LeafInfo>, PredictError> {
        Ok(self.fitted_parts()?.0.leaf_info())
    }

    pub fn target_schema(&self) -> Result<Vec<(String, LogicalDType)>, PredictError> {
        Ok(self.fitted_parts()?.0.target_schema())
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
            let contribution = crate::balancing::member_pair_contribution(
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

impl crate::PredictDistribution for BalancingPartitionTree {
    fn predict_distribution(
        &self,
        x: &PTFrame,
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
}

impl EstimatorCapabilities for BalancingPartitionTree {
    const NAME: &'static str = "BalancingPartitionTree";
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm] =
        &[OutcomeForm::Point, OutcomeForm::QuantizedInterval];
}

impl BalancingPartitionTree {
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
        let targets = self.target_schema()?;
        crate::balancing::distribution::point_predictions(&distributions, &targets, labels)
    }
}

impl BalancingPartitionTree {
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
        self.normalization
            .parse::<DensityRatioNormalization>()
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
        let built = BalancingTreeBuilder {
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
            split_selection: self.split_selection,
            reference_measure: self.reference_measure,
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
}

#[cfg(test)]
mod paired_prediction_tests {
    use super::*;
    use crate::conf::target_name;
    use arrow_array::record_batch;

    #[test]
    fn paired_tree_prediction_never_materializes_batch_leaf_lists() {
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
        let mut model = BalancingPartitionTree::with_defaults();
        model.max_leaves = Some(4);
        let fitted = model.fit(&x, &y, None).unwrap();
        let tree = fitted.tree.as_ref().unwrap();
        let reference = fitted.reference.as_ref().unwrap();
        let feature_dataset = fitted.prediction_dataset(&x).unwrap();
        let prefixed_y = align_target_columns(&y, &[target_name("t")]).unwrap();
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
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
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
