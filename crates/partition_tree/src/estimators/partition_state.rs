//! Compact fitted prediction state and bounded diagnostics for partition trees.
//!
//! Builder [`Tree`] values remain the fit/research representation. This module
//! snapshots their prediction-sufficient leaf state into a schema-indexed
//! [`CompactTree`] and keeps gain/history diagnostics separate, so production
//! artifacts can omit research data without changing prediction semantics.

use std::collections::HashMap;
use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use crate::api::PredictError;

use rayon::prelude::*;

use crate::artifact::{LoadError, LoadOptions, SaveError};
use crate::dataset_view::{DatasetView, LogicalDType};
use crate::predict::{
    AxisId, AxisRole, CompactNode, CompactRule, CompactTree, ConditionedCell, MeanVector, NodeId,
    OutcomeRegion, PiecewiseConstantDistribution, PredictionSchema,
};
use crate::tree::{FittedNode, LeafInfo, SplitRecord, Tree};

enum PointValues {
    Numeric(Vec<f64>),
    Labels(Vec<String>),
}

/// Prediction-sufficient payload for one partition-tree leaf.
///
/// Only target-axis constraints are retained here. Feature constraints remain
/// represented once by the split path in [`CompactTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionLeaf {
    pub outcome: OutcomeRegion,
    pub w_xy: f64,
    pub w_x: f64,
    pub w_y: f64,
    smoothed_mass: Option<f64>,
}

impl PartitionLeaf {
    /// Checked runtime construction used by artifact conversion.
    pub fn try_new(
        outcome: OutcomeRegion,
        w_xy: f64,
        w_x: f64,
        w_y: f64,
    ) -> Result<Self, LoadError> {
        let leaf = Self {
            outcome,
            w_xy,
            w_x,
            w_y,
            smoothed_mass: None,
        };
        leaf.validate_numeric("partition_leaf")?;
        Ok(leaf)
    }

    fn try_from_node(node: &FittedNode, schema: &PredictionSchema) -> Result<Self, SaveError> {
        let outcome = OutcomeRegion::try_from_cell(&node.cell, schema)?;
        Self::try_new(outcome, node.w_xy, node.w_x, node.w_y).map_err(SaveError::not_representable)
    }

    fn validate(&self, schema: &PredictionSchema, path: &str) -> Result<(), LoadError> {
        self.validate_numeric(path)?;
        self.outcome.validate(schema)
    }

    fn validate_numeric(&self, path: &str) -> Result<(), LoadError> {
        for (name, value) in [("w_xy", self.w_xy), ("w_x", self.w_x), ("w_y", self.w_y)] {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid_artifact(
                    format!("{path}.{name}"),
                    "mass must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    /// Conditional mass before normalization over reachable leaves.
    pub fn conditional_mass(&self) -> f64 {
        if let Some(mass) = self.smoothed_mass {
            return mass;
        }
        if self.w_x > 0.0 {
            self.w_xy / self.w_x
        } else {
            0.0
        }
    }

    /// Conditional density before normalization over reachable leaves.
    pub fn conditional_density(&self) -> f64 {
        let volume = self.outcome.target_volume();
        if let Some(mass) = self.smoothed_mass {
            return if volume > 0.0 { mass / volume } else { 0.0 };
        }
        if self.w_x > 0.0 && volume > 0.0 {
            self.w_xy / (self.w_x * volume)
        } else {
            0.0
        }
    }

    /// Empirical-Y-measure density weight `w_xy / (w_x * w_y)`.
    pub fn balanced_weight(&self) -> f64 {
        if self.w_x > 0.0 && self.w_y > 0.0 {
            self.w_xy / (self.w_x * self.w_y)
        } else {
            0.0
        }
    }

    fn conditioned_cell(&self, schema: &PredictionSchema) -> Result<ConditionedCell, LoadError> {
        Ok(ConditionedCell::new(
            self.outcome.target_rules(schema)?,
            self.conditional_mass(),
        ))
    }
}

/// Compact tree predictor with one shared fitted schema.
#[derive(Debug, Clone)]
pub struct PartitionTreePredictor {
    schema: std::sync::Arc<PredictionSchema>,
    root_rules: Box<[(AxisId, CompactRule)]>,
    tree: CompactTree<PartitionLeaf>,
}

impl PartitionTreePredictor {
    pub(crate) fn validation_scratch_bytes_for_parts(
        schema: &PredictionSchema,
        root_rules: &[(AxisId, CompactRule)],
        tree: &CompactTree<PartitionLeaf>,
    ) -> Result<u64, LoadError> {
        Ok(
            CompactTree::<PartitionLeaf>::validation_scratch_bytes_for_parts(
                schema,
                tree.nodes().len(),
                tree.leaf_payloads().len(),
            )?
            .saturating_add(compact_path_validation_scratch_bytes(root_rules, tree)?),
        )
    }

    /// Converts a fit-oriented tree into compact prediction state.
    pub fn try_from_tree(tree: &Tree, schema: PredictionSchema) -> Result<Self, SaveError> {
        Self::try_from_tree_with_shared_schema(tree, std::sync::Arc::new(schema))
    }

    /// Converts a builder tree while sharing one schema allocation across
    /// every member of a fitted forest.
    pub fn try_from_tree_with_shared_schema(
        tree: &Tree,
        schema: std::sync::Arc<PredictionSchema>,
    ) -> Result<Self, SaveError> {
        let root = tree
            .nodes
            .first()
            .ok_or_else(|| SaveError::not_representable("builder tree has no root node"))?;
        let root_rules = compact_root_rules(&root.cell, schema.as_ref())?;
        let compact = CompactTree::try_from_tree(tree, schema.as_ref(), |_node_id, node| {
            PartitionLeaf::try_from_node(node, schema.as_ref())
        })?;
        let mut options = LoadOptions::default();
        options.max_nodes = u32::MAX;
        Self::try_from_shared_parts(schema, root_rules, compact, &options)
            .map_err(SaveError::not_representable)
    }

    /// Checked construction boundary used after runtime/artifact conversion.
    pub fn try_from_parts(
        schema: PredictionSchema,
        root_rules: Vec<(AxisId, CompactRule)>,
        tree: CompactTree<PartitionLeaf>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        enforce_allocation_limit(allocation_bytes::<PredictionSchema>(1), options)?;
        Self::try_from_shared_parts(std::sync::Arc::new(schema), root_rules, tree, options)
    }

    /// Checked construction boundary with a caller-owned shared schema.
    pub fn try_from_shared_parts(
        schema: std::sync::Arc<PredictionSchema>,
        root_rules: Vec<(AxisId, CompactRule)>,
        tree: CompactTree<PartitionLeaf>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        let predictor = Self {
            schema,
            root_rules: root_rules.into_boxed_slice(),
            tree,
        };
        predictor.validate(options)?;
        Ok(predictor)
    }

    fn validate(&self, options: &LoadOptions) -> Result<(), LoadError> {
        self.tree.validate(self.schema.as_ref(), options)?;
        validate_root_rules(&self.root_rules, self.schema.as_ref())?;
        for (payload_id, leaf) in self.tree.leaf_payloads().iter().enumerate() {
            leaf.validate(
                self.schema.as_ref(),
                &format!("partition_predictor.leaves[{payload_id}]"),
            )?;
        }
        validate_leaf_outcomes(self.schema.as_ref(), &self.root_rules, &self.tree, options)
    }

    pub fn schema(&self) -> &PredictionSchema {
        self.schema.as_ref()
    }

    /// Shared schema allocation used by forest members.
    pub fn shared_schema(&self) -> &std::sync::Arc<PredictionSchema> {
        &self.schema
    }

    pub fn tree(&self) -> &CompactTree<PartitionLeaf> {
        &self.tree
    }

    /// Canonical fitted root constraint for every schema axis.
    pub fn root_rules(&self) -> &[(AxisId, CompactRule)] {
        &self.root_rules
    }

    pub fn predict_leaves_x(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        self.tree.predict_leaves_x(self.schema.as_ref(), dataset)
    }

    pub fn predict_leaves_xy(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        self.tree.predict_leaves_xy(self.schema.as_ref(), dataset)
    }

    /// Estimator-facing alias for feature-only arena leaf assignment.
    pub fn apply_x(&self, dataset: &dyn DatasetView) -> Result<Vec<Vec<usize>>, PredictError> {
        self.predict_leaves_x(dataset)
    }

    /// Estimator-facing alias for joint feature/target arena leaf assignment.
    pub fn apply_xy(&self, dataset: &dyn DatasetView) -> Result<Vec<Vec<usize>>, PredictError> {
        self.predict_leaves_xy(dataset)
    }

    /// Builds target-rule cells once for this prediction call, then reuses
    /// them across all rows without retaining derived duplicate fitted state.
    pub fn predict_distributions(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<PiecewiseConstantDistribution>, PredictError> {
        let conditioned_cells = self.conditioned_cells()?;
        self.predict_leaves_x(dataset)?
            .into_par_iter()
            .map(|node_ids| {
                let cells = node_ids
                    .into_iter()
                    .map(|node_id| self.conditioned_cell(node_id, &conditioned_cells).cloned())
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(PiecewiseConstantDistribution::from_cells(cells))
            })
            .collect()
    }

    pub(crate) fn shared_distributions(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Arc<PiecewiseConstantDistribution>>, PredictError> {
        let cells = self.conditioned_cells()?;
        let mut cache = HashMap::new();
        self.predict_leaves_x(dataset)?
            .into_iter()
            .map(|leaves| {
                let law = match cache.entry(leaves) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let matched = entry
                            .key()
                            .iter()
                            .map(|&i| self.conditioned_cell(i, &cells).cloned())
                            .collect::<Result<Vec<_>, _>>()?;
                        entry.insert(Arc::new(PiecewiseConstantDistribution::from_cells(matched)))
                    }
                };
                Ok(Arc::clone(law))
            })
            .collect()
    }

    pub fn predict_mean_vectors(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<MeanVector>, PredictError> {
        Ok(self
            .predict_distributions(dataset)?
            .into_iter()
            .map(|distribution| distribution.mean_vector())
            .collect())
    }

    pub fn predict_frame(&self, dataset: &dyn DatasetView) -> Result<crate::PTFrame, PredictError> {
        self.mean_vectors_to_frame(&self.predict_mean_vectors(dataset)?)
    }

    pub fn mean_vectors_to_frame(
        &self,
        means: &[MeanVector],
    ) -> Result<crate::PTFrame, PredictError> {
        use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
        let columns = self
            .point_columns(means)?
            .into_iter()
            .map(|(name, values)| {
                let array: ArrayRef = match values {
                    PointValues::Numeric(values) => Arc::new(Float64Array::from(values)),
                    PointValues::Labels(values) => Arc::new(StringArray::from(values)),
                };
                (crate::conf::original_target_name(name), array)
            });
        let batch = RecordBatch::try_from_iter(columns)
            .map_err(|error| invalid_prediction(error.to_string()))?;
        crate::PTFrame::from_batch(batch).map_err(invalid_prediction)
    }

    fn point_columns(
        &self,
        mean_vectors: &[MeanVector],
    ) -> Result<Vec<(&str, PointValues)>, PredictError> {
        let mut targets = self
            .schema()
            .axes()
            .iter()
            .enumerate()
            .filter(|(_, axis)| axis.role == AxisRole::Target)
            .map(|(index, axis)| {
                AxisId::try_from(index)
                    .map(|axis_id| (axis_id, axis))
                    .map_err(|_| invalid_prediction("target axis ID exceeds u32::MAX"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        targets.sort_by(|left, right| left.1.name.cmp(&right.1.name));

        let mut columns = Vec::new();
        columns.try_reserve_exact(targets.len()).map_err(|_| {
            invalid_prediction("unable to allocate point-prediction output columns")
        })?;
        for (axis_id, axis) in targets {
            match axis.dtype {
                LogicalDType::Continuous
                | LogicalDType::Integer
                | LogicalDType::QuantizedContinuous(_) => {
                    let values = mean_vectors
                        .iter()
                        .map(|mean| {
                            mean.get(axis.name.as_str())
                                .and_then(|value| value.first().copied())
                                .unwrap_or(f64::NAN)
                        })
                        .collect::<Vec<_>>();
                    columns.push((&*axis.name, PointValues::Numeric(values)));
                }
                LogicalDType::Categorical => {
                    let rule = canonical_root_rule(&self.root_rules, axis_id)?;
                    let CompactRule::Categorical { domain, .. } = rule else {
                        return Err(invalid_prediction(format!(
                            "categorical target {:?} has a non-categorical fitted root rule",
                            axis.name
                        )));
                    };
                    let domain = domain.as_ref();
                    let values = mean_vectors
                        .iter()
                        .map(|mean| match mean.get(axis.name.as_str()) {
                            Some(probabilities) if !probabilities.is_empty() => probabilities
                                .iter()
                                .enumerate()
                                .max_by(|(_, left), (_, right)| {
                                    left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .and_then(|(index, _)| domain.get(index))
                                .and_then(|category_id| usize::try_from(*category_id).ok())
                                .and_then(|category_id| axis.categories.get(category_id).cloned())
                                .unwrap_or_else(|| "unknown".to_string()),
                            _ => "unknown".to_string(),
                        })
                        .collect::<Vec<_>>();
                    columns.push((&*axis.name, PointValues::Labels(values)));
                }
            }
        }
        Ok(columns)
    }

    /// Target metadata in the same deterministic name order as [`Tree`].
    pub fn target_schema(&self) -> Vec<(String, LogicalDType)> {
        let mut targets = self
            .schema
            .axes()
            .iter()
            .filter(|axis| axis.role == AxisRole::Target)
            .map(|axis| (axis.name.clone(), axis.dtype))
            .collect::<Vec<_>>();
        targets.sort_by(|left, right| left.0.cmp(&right.0));
        targets
    }

    /// Leaf metrics in original arena-node order.
    pub fn leaf_info(&self) -> Result<Vec<LeafInfo>, PredictError> {
        let depths = self.depths()?;
        self.tree
            .nodes()
            .iter()
            .enumerate()
            .filter_map(|(node_index, node)| {
                matches!(node, CompactNode::Leaf { .. }).then_some((node_index, node))
            })
            .map(|(node_index, _)| {
                let node_id = NodeId::try_from(node_index).map_err(|_| {
                    invalid_prediction(format!("leaf node index {node_index} exceeds u32::MAX"))
                })?;
                let leaf = self.tree.leaf_payload(node_id).ok_or_else(|| {
                    invalid_prediction(format!("leaf node {node_index} has no payload"))
                })?;
                let target_volume = leaf.outcome.target_volume();
                let conditional_density = leaf.conditional_density();
                Ok(LeafInfo {
                    index: node_index,
                    depth: usize::try_from(depths[node_index]).map_err(|_| {
                        invalid_prediction(format!("leaf depth cannot be indexed at {node_index}"))
                    })?,
                    w_xy: leaf.w_xy,
                    w_x: leaf.w_x,
                    w_y: leaf.w_y,
                    conditional_density,
                    target_volume,
                })
            })
            .collect()
    }

    /// Reconstructs complete compact path constraints without storing feature
    /// cells in leaf payloads. Target rules are replaced by the authoritative
    /// leaf outcome region before results are returned.
    pub fn leaf_path_constraints(
        &self,
    ) -> Result<Vec<(NodeId, Box<[(AxisId, CompactRule)]>)>, PredictError> {
        let mut paths = try_filled_owned(self.tree.nodes().len(), None, "leaf inspection paths")
            .map_err(load_as_prediction)?;
        walk_compact_paths(
            &self.schema,
            &self.root_rules,
            &self.tree,
            None,
            |node_id, _, _, path| {
                if self.tree.leaf_payload(node_id).is_none() {
                    return Ok(());
                }
                let mut constraints = Vec::new();
                constraints.try_reserve_exact(path.len()).map_err(|_| {
                    invalid_artifact(
                        format!("leaf[{node_id}].path_constraints"),
                        "unable to allocate explicit leaf inspection path",
                    )
                })?;
                for (axis, rule) in path.iter().enumerate() {
                    constraints.push((
                        AxisId::try_from(axis).map_err(|_| {
                            invalid_artifact(
                                format!("leaf[{node_id}].path_constraints"),
                                "axis index exceeds u32::MAX",
                            )
                        })?,
                        rule.try_clone_runtime(&format!(
                            "leaf[{node_id}].path_constraints[{axis}]"
                        ))?,
                    ));
                }
                paths[usize::try_from(node_id).map_err(|_| {
                    invalid_artifact(
                        format!("leaf[{node_id}].path_constraints"),
                        "leaf node ID cannot be indexed",
                    )
                })?] = Some(constraints.into_boxed_slice());
                Ok(())
            },
        )
        .map_err(load_as_prediction)?;

        let mut output = Vec::new();
        output
            .try_reserve_exact(self.tree.leaf_payloads().len())
            .map_err(|_| invalid_prediction("unable to allocate leaf inspection output"))?;
        for (node_index, node) in self.tree.nodes().iter().enumerate() {
            if !matches!(node, CompactNode::Leaf { .. }) {
                continue;
            }
            let node_id = NodeId::try_from(node_index).map_err(|_| {
                invalid_prediction(format!("leaf node index {node_index} exceeds u32::MAX"))
            })?;
            let path = paths[node_index].take().ok_or_else(|| {
                invalid_prediction(format!("leaf node {node_index} has no reconstructed path"))
            })?;
            output.push((node_id, path));
        }
        Ok(output)
    }

    fn conditioned_cells(&self) -> Result<Vec<ConditionedCell>, PredictError> {
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(self.tree.leaf_payloads().len())
            .map_err(|_| invalid_prediction("unable to allocate prediction leaf cells"))?;
        for leaf in self.tree.leaf_payloads() {
            cells.push(
                leaf.conditioned_cell(&self.schema)
                    .map_err(load_as_prediction)?,
            );
        }
        Ok(cells)
    }

    fn conditioned_cell<'a>(
        &self,
        node_id: usize,
        conditioned_cells: &'a [ConditionedCell],
    ) -> Result<&'a ConditionedCell, PredictError> {
        let node =
            self.tree.nodes().get(node_id).ok_or_else(|| {
                invalid_prediction(format!("leaf node {node_id} is out of bounds"))
            })?;
        let CompactNode::Leaf { payload } = node else {
            return Err(invalid_prediction(format!("node {node_id} is not a leaf")));
        };
        conditioned_cells
            .get(usize::try_from(*payload).map_err(|_| {
                invalid_prediction(format!("payload ID {payload} cannot be indexed"))
            })?)
            .ok_or_else(|| invalid_prediction(format!("payload ID {payload} is out of bounds")))
    }

    fn depths(&self) -> Result<Vec<u32>, PredictError> {
        let mut depths = vec![None; self.tree.nodes().len()];
        let mut stack = vec![(0_u32, 0_u32)];
        while let Some((node_id, depth)) = stack.pop() {
            let index = usize::try_from(node_id)
                .map_err(|_| invalid_prediction(format!("node ID {node_id} cannot be indexed")))?;
            if depths.get(index).and_then(|depth| *depth).is_some() {
                return Err(invalid_prediction(format!(
                    "node {node_id} was reached more than once"
                )));
            }
            let slot = depths
                .get_mut(index)
                .ok_or_else(|| invalid_prediction(format!("node ID {node_id} is out of bounds")))?;
            *slot = Some(depth);
            if let CompactNode::Split { left, right, .. } = self.tree.nodes()[index] {
                let child_depth = depth
                    .checked_add(1)
                    .ok_or_else(|| invalid_prediction("tree depth exceeds u32::MAX"))?;
                stack.push((right, child_depth));
                stack.push((left, child_depth));
            }
        }
        depths
            .into_iter()
            .enumerate()
            .map(|(index, depth)| {
                depth.ok_or_else(|| invalid_prediction(format!("node {index} is unreachable")))
            })
            .collect()
    }
}

fn canonical_root_rule(
    root_rules: &[(AxisId, CompactRule)],
    axis_id: AxisId,
) -> Result<&CompactRule, PredictError> {
    canonical_root_rule_with_probe(root_rules, axis_id, || {})
}

fn canonical_root_rule_with_probe<F>(
    root_rules: &[(AxisId, CompactRule)],
    axis_id: AxisId,
    mut probe: F,
) -> Result<&CompactRule, PredictError>
where
    F: FnMut(),
{
    let index = usize::try_from(axis_id)
        .map_err(|_| invalid_prediction(format!("root-rule axis ID {axis_id} exceeds usize")))?;
    let (stored_axis_id, rule) = root_rules.get(index).ok_or_else(|| {
        invalid_prediction(format!(
            "root rule for canonical axis ID {axis_id} is out of bounds"
        ))
    })?;
    probe();
    if *stored_axis_id != axis_id {
        return Err(invalid_prediction(format!(
            "root rule at canonical position {index} stores axis ID {stored_axis_id}, expected {axis_id}"
        )));
    }
    Ok(rule)
}

/// Deterministic raw cumulative split gains keyed by fixed-width axis IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureImportances {
    raw: Box<[(AxisId, f64)]>,
}

impl FeatureImportances {
    pub fn try_from_raw(
        raw: Vec<(AxisId, f64)>,
        schema: &PredictionSchema,
    ) -> Result<Self, LoadError> {
        let feature_importances = Self {
            raw: raw.into_boxed_slice(),
        };
        feature_importances.validate(schema)?;
        Ok(feature_importances)
    }

    fn validate(&self, schema: &PredictionSchema) -> Result<(), LoadError> {
        let mut previous = None;
        for (index, (axis, gain)) in self.raw.iter().enumerate() {
            if schema.axis(*axis).is_none() {
                return Err(invalid_artifact(
                    format!("feature_importances.raw[{index}].axis"),
                    format!("axis ID {axis} is out of bounds"),
                ));
            }
            if previous.is_some_and(|previous| previous >= *axis) {
                return Err(invalid_artifact(
                    format!("feature_importances.raw[{index}].axis"),
                    "axis IDs must be unique and strictly ordered",
                ));
            }
            if !gain.is_finite() || *gain <= 0.0 {
                return Err(invalid_artifact(
                    format!("feature_importances.raw[{index}].gain"),
                    "raw gain must be finite and positive",
                ));
            }
            previous = Some(*axis);
        }
        Ok(())
    }

    pub fn try_from_tree(tree: &Tree, schema: &PredictionSchema) -> Result<Self, SaveError> {
        let mut gains = vec![0.0_f64; schema.axes().len()];
        for record in &tree.split_history {
            if !record.gain.is_finite() || record.gain <= 0.0 {
                continue;
            }
            let axis = schema.axis_id(&record.col_name).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "split history references axis {:?} outside prediction schema",
                    record.col_name
                ))
            })?;
            let index = usize::try_from(axis).map_err(SaveError::not_representable)?;
            gains[index] += record.gain;
            if !gains[index].is_finite() {
                return Err(SaveError::not_representable(format!(
                    "cumulative gain for axis {:?} is not finite",
                    record.col_name
                )));
            }
        }
        let raw = gains
            .into_iter()
            .enumerate()
            .filter(|(_, gain)| *gain > 0.0)
            .map(|(axis, gain)| {
                AxisId::try_from(axis)
                    .map(|axis| (axis, gain))
                    .map_err(SaveError::not_representable)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_from_raw(raw, schema).map_err(SaveError::not_representable)
    }

    pub fn raw(&self) -> &[(AxisId, f64)] {
        &self.raw
    }

    pub fn values(&self, schema: &PredictionSchema, normalize: bool) -> HashMap<String, f64> {
        let total = normalize.then(|| self.raw.iter().map(|(_, gain)| gain).sum::<f64>());
        self.raw
            .iter()
            .filter_map(|(axis, gain)| {
                schema.axis(*axis).map(|spec| {
                    let value = match total {
                        Some(total) if total > 0.0 => *gain / total,
                        _ => *gain,
                    };
                    (spec.name.clone(), value)
                })
            })
            .collect()
    }
}

/// Essential bounded diagnostics retained in production state.
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionTreeDiagnostics {
    pub feature_importances: FeatureImportances,
}

impl PartitionTreeDiagnostics {
    pub fn try_from_tree(tree: &Tree, schema: &PredictionSchema) -> Result<Self, SaveError> {
        Ok(Self {
            feature_importances: FeatureImportances::try_from_tree(tree, schema)?,
        })
    }

    pub fn try_from_parts(
        feature_importances: FeatureImportances,
        schema: &PredictionSchema,
    ) -> Result<Self, LoadError> {
        feature_importances.validate(schema)?;
        Ok(Self {
            feature_importances,
        })
    }

    fn validate(&self, schema: &PredictionSchema) -> Result<(), LoadError> {
        self.feature_importances.validate(schema)
    }

    pub fn feature_importances(
        &self,
        schema: &PredictionSchema,
        normalize: bool,
    ) -> HashMap<String, f64> {
        self.feature_importances.values(schema, normalize)
    }
}

/// Research-only snapshot for one builder node.
#[derive(Debug, Clone, PartialEq)]
pub struct ResearchNode {
    pub node_id: NodeId,
    pub depth: u32,
    pub parent: Option<NodeId>,
    pub split_axis: Option<AxisId>,
    pub w_xy: f64,
    pub w_x: f64,
    pub w_y: f64,
    pub gain: Option<f64>,
    path_constraints: Box<[(AxisId, CompactRule)]>,
}

impl ResearchNode {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        node_id: NodeId,
        depth: u32,
        parent: Option<NodeId>,
        split_axis: Option<AxisId>,
        w_xy: f64,
        w_x: f64,
        w_y: f64,
        gain: Option<f64>,
        path_constraints: Vec<(AxisId, CompactRule)>,
        schema: &PredictionSchema,
    ) -> Result<Self, LoadError> {
        let node = Self {
            node_id,
            depth,
            parent,
            split_axis,
            w_xy,
            w_x,
            w_y,
            gain,
            path_constraints: path_constraints.into_boxed_slice(),
        };
        node.validate_local(schema, "research_node")?;
        Ok(node)
    }

    pub fn path_constraints(&self) -> &[(AxisId, CompactRule)] {
        &self.path_constraints
    }

    /// Conditional density reconstructed from the compact target path.
    pub fn conditional_density(&self, schema: &PredictionSchema) -> Result<f64, LoadError> {
        let volume = self
            .path_constraints
            .iter()
            .try_fold(1.0, |volume, (axis, rule)| {
                let spec = schema.axis(*axis).ok_or_else(|| {
                    invalid_artifact(
                        "research_node.path_constraints",
                        format!("axis ID {axis} is out of bounds"),
                    )
                })?;
                if spec.role == AxisRole::Target {
                    Ok::<_, LoadError>(volume * rule.volume())
                } else {
                    Ok(volume)
                }
            })?;
        if self.w_x > 0.0 && volume > 0.0 {
            Ok(self.w_xy / (self.w_x * volume))
        } else {
            Ok(0.0)
        }
    }

    fn validate_local(&self, schema: &PredictionSchema, path: &str) -> Result<(), LoadError> {
        for (name, value) in [("w_xy", self.w_xy), ("w_x", self.w_x), ("w_y", self.w_y)] {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid_artifact(
                    format!("{path}.{name}"),
                    "mass must be finite and non-negative",
                ));
            }
        }
        if self.gain.is_some_and(|gain| !gain.is_finite()) {
            return Err(invalid_artifact(
                format!("{path}.gain"),
                "gain must be finite when present",
            ));
        }
        if let Some(axis) = self.split_axis {
            if schema.axis(axis).is_none() {
                return Err(invalid_artifact(
                    format!("{path}.split_axis"),
                    format!("axis ID {axis} is out of bounds"),
                ));
            }
        }
        validate_compact_path(
            self.path_constraints(),
            schema,
            &format!("{path}.path_constraints"),
        )
    }
}

/// Optional detailed node and split history retained by direct fits/research artifacts.
#[derive(Debug, Clone)]
pub struct PartitionResearchDiagnostics {
    nodes: Vec<ResearchNode>,
    split_history: Vec<SplitRecord>,
}

impl PartitionResearchDiagnostics {
    pub(crate) fn validation_scratch_bytes(
        predictor: &PartitionTreePredictor,
    ) -> Result<u64, LoadError> {
        Ok(
            compact_path_validation_scratch_bytes(predictor.root_rules(), predictor.tree())?
                .saturating_add(allocation_bytes::<bool>(predictor.tree().nodes().len())),
        )
    }

    pub fn try_from_tree(
        tree: &Tree,
        predictor: &PartitionTreePredictor,
    ) -> Result<Self, SaveError> {
        let schema = predictor.schema();
        let mut gains = try_filled_owned(tree.nodes.len(), None, "research gains")
            .map_err(SaveError::not_representable)?;
        for record in &tree.split_history {
            let slot = gains.get_mut(record.parent_index).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "split parent {} is outside builder arena",
                    record.parent_index
                ))
            })?;
            if slot.replace(record.gain).is_some() {
                return Err(SaveError::not_representable(format!(
                    "builder split parent {} appears more than once",
                    record.parent_index
                )));
            }
        }
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(tree.nodes.len()).map_err(|_| {
            SaveError::not_representable("unable to allocate research-node snapshot")
        })?;
        for (node_index, node) in tree.nodes.iter().enumerate() {
            let node_id = NodeId::try_from(node_index).map_err(SaveError::not_representable)?;
            let depth = u32::try_from(node.depth).map_err(|_| {
                SaveError::not_representable(format!(
                    "builder node {node_index} depth {} exceeds u32::MAX",
                    node.depth
                ))
            })?;
            let parent = node
                .parent
                .map(NodeId::try_from)
                .transpose()
                .map_err(SaveError::not_representable)?;
            let split_axis = node
                .split_col
                .as_deref()
                .map(|name| {
                    schema.axis_id(name).ok_or_else(|| {
                        SaveError::not_representable(format!(
                            "builder node {node_index} references axis {name:?} outside schema"
                        ))
                    })
                })
                .transpose()?;
            let path_constraints = compact_cell_rules(&node.cell, schema)?;
            nodes.push(
                ResearchNode::try_new(
                    node_id,
                    depth,
                    parent,
                    split_axis,
                    node.w_xy,
                    node.w_x,
                    node.w_y,
                    gains[node_index],
                    path_constraints,
                    schema,
                )
                .map_err(SaveError::not_representable)?,
            );
        }
        let mut options = LoadOptions::default();
        options.max_nodes = u32::MAX;
        Self::try_from_parts(nodes, tree.split_history.clone(), predictor, &options)
            .map_err(SaveError::not_representable)
    }

    pub fn try_from_parts(
        nodes: Vec<ResearchNode>,
        split_history: Vec<SplitRecord>,
        predictor: &PartitionTreePredictor,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        Self::validate_parts(&nodes, &split_history, predictor, options)?;
        Ok(Self {
            nodes,
            split_history,
        })
    }

    fn validate_parts(
        nodes: &[ResearchNode],
        split_history: &[SplitRecord],
        predictor: &PartitionTreePredictor,
        options: &LoadOptions,
    ) -> Result<(), LoadError> {
        let schema = predictor.schema();
        let actual = u64::try_from(nodes.len()).unwrap_or(u64::MAX);
        if actual > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual,
            });
        }
        if nodes.is_empty() {
            return Err(invalid_artifact(
                "research.nodes",
                "research snapshot must contain the complete nonempty arena",
            ));
        }
        if nodes.len() != predictor.tree().nodes().len() {
            return Err(invalid_artifact(
                "research.nodes",
                format!(
                    "research node count {} does not match predictor node count {}",
                    nodes.len(),
                    predictor.tree().nodes().len()
                ),
            ));
        }
        for (index, node) in nodes.iter().enumerate() {
            if usize::try_from(node.node_id).ok() != Some(index) {
                return Err(invalid_artifact(
                    format!("research.nodes[{index}].node_id"),
                    "node IDs must equal canonical arena positions",
                ));
            }
            node.validate_local(schema, &format!("research.nodes[{index}]"))?;
        }

        walk_compact_paths(
            schema,
            predictor.root_rules(),
            predictor.tree(),
            Some(options),
            |node_id, expected_parent, expected_depth, expected_path| {
                let index = usize::try_from(node_id).map_err(|_| {
                    invalid_artifact(
                        "research.nodes",
                        format!("node ID {node_id} cannot be indexed"),
                    )
                })?;
                let actual_node = &nodes[index];
                if actual_node.parent != expected_parent {
                    return Err(invalid_artifact(
                        format!("research.nodes[{index}].parent"),
                        format!(
                            "parent {:?} does not match predictor parent {expected_parent:?}",
                            actual_node.parent
                        ),
                    ));
                }
                if actual_node.depth != expected_depth {
                    return Err(invalid_artifact(
                        format!("research.nodes[{index}].depth"),
                        format!(
                            "depth {} does not match predictor depth {expected_depth}",
                            actual_node.depth
                        ),
                    ));
                }
                if !compact_paths_exact(actual_node.path_constraints(), expected_path) {
                    return Err(invalid_artifact(
                        format!("research.nodes[{index}].path_constraints"),
                        "research path does not match the path propagated through predictor topology",
                    ));
                }
                match &predictor.tree().nodes()[index] {
                    CompactNode::Split { axis, .. } => {
                        if actual_node.split_axis != Some(*axis) || actual_node.gain.is_none() {
                            return Err(invalid_artifact(
                                format!("research.nodes[{index}]"),
                                "internal-node split axis/gain does not match predictor topology",
                            ));
                        }
                    }
                    CompactNode::Leaf { .. } => {
                        if actual_node.split_axis.is_some() || actual_node.gain.is_some() {
                            return Err(invalid_artifact(
                                format!("research.nodes[{index}]"),
                                "leaf research node must not contain split axis or gain",
                            ));
                        }
                        let leaf = predictor.tree().leaf_payload(node_id).ok_or_else(|| {
                            invalid_artifact(
                                format!("research.nodes[{index}]"),
                                "predictor leaf has no payload",
                            )
                        })?;
                        for (name, actual_mass, expected_mass) in [
                            ("w_xy", actual_node.w_xy, leaf.w_xy),
                            ("w_x", actual_node.w_x, leaf.w_x),
                            ("w_y", actual_node.w_y, leaf.w_y),
                        ] {
                            if actual_mass.to_bits() != expected_mass.to_bits() {
                                return Err(invalid_artifact(
                                    format!("research.nodes[{index}].{name}"),
                                    "leaf mass does not match predictor payload",
                                ));
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;

        let expected_splits = predictor
            .tree()
            .nodes()
            .iter()
            .filter(|node| matches!(node, CompactNode::Split { .. }))
            .count();
        if split_history.len() != expected_splits {
            return Err(invalid_artifact(
                "research.split_history",
                format!(
                    "split history count {} does not match predictor split count {expected_splits}",
                    split_history.len()
                ),
            ));
        }
        enforce_allocation_limit(allocation_bytes::<bool>(nodes.len()), options)?;
        let mut seen = try_filled_owned(nodes.len(), false, "research split-parent markers")?;
        for (index, record) in split_history.iter().enumerate() {
            for (field, node_id) in [
                ("parent_index", record.parent_index),
                ("left_child_index", record.left_child_index),
                ("right_child_index", record.right_child_index),
            ] {
                let fixed = NodeId::try_from(node_id).map_err(|_| {
                    invalid_artifact(
                        format!("research.split_history[{index}].{field}"),
                        format!("node index {node_id} exceeds u32::MAX"),
                    )
                })?;
                if u64::from(fixed) >= actual {
                    return Err(invalid_artifact(
                        format!("research.split_history[{index}].{field}"),
                        format!("node ID {fixed} is out of bounds"),
                    ));
                }
            }
            if !record.gain.is_finite() {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}].gain"),
                    "gain must be finite",
                ));
            }
            let axis = schema.axis_id(&record.col_name).ok_or_else(|| {
                invalid_artifact(
                    format!("research.split_history[{index}].col_name"),
                    format!("axis {:?} is outside prediction schema", record.col_name),
                )
            })?;
            let axis_spec = schema.axis(axis).ok_or_else(|| {
                invalid_artifact(
                    format!("research.split_history[{index}].col_name"),
                    format!("axis ID {axis} is out of bounds"),
                )
            })?;
            let expected_kind = match axis_spec.role {
                AxisRole::Feature => crate::split_result::SplitKind::XSplit,
                AxisRole::Target => crate::split_result::SplitKind::YSplit,
            };
            if record.split_kind != expected_kind {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}].split_kind"),
                    "split kind does not match the schema axis role",
                ));
            }
            let expected_left = index.checked_mul(2).and_then(|id| id.checked_add(1));
            let expected_right = index.checked_mul(2).and_then(|id| id.checked_add(2));
            if expected_left != Some(record.left_child_index)
                || expected_right != Some(record.right_child_index)
            {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}]"),
                    "history order does not match canonical child creation IDs",
                ));
            }
            let compact_node = &predictor.tree().nodes()[record.parent_index];
            let CompactNode::Split {
                axis: compact_axis,
                left,
                right,
                ..
            } = compact_node
            else {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}].parent_index"),
                    "split history parent is a predictor leaf",
                ));
            };
            if *compact_axis != axis
                || usize::try_from(*left).ok() != Some(record.left_child_index)
                || usize::try_from(*right).ok() != Some(record.right_child_index)
            {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}]"),
                    "split axis or children do not match predictor topology",
                ));
            }
            let research_parent = &nodes[record.parent_index];
            if research_parent.split_axis != Some(axis)
                || research_parent.gain.map(f64::to_bits) != Some(record.gain.to_bits())
            {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}].gain"),
                    "split axis/gain does not match its research parent node",
                ));
            }
            if std::mem::replace(&mut seen[record.parent_index], true) {
                return Err(invalid_artifact(
                    format!("research.split_history[{index}].parent_index"),
                    "split parent appears more than once",
                ));
            }
            validate_research_split_masses(index, record, &nodes, axis_spec.role)?;
        }
        for (index, node) in predictor.tree().nodes().iter().enumerate() {
            if matches!(node, CompactNode::Split { .. }) && !seen[index] {
                return Err(invalid_artifact(
                    "research.split_history",
                    format!("predictor split node {index} is missing from history"),
                ));
            }
        }
        Ok(())
    }

    pub fn nodes(&self) -> &[ResearchNode] {
        &self.nodes
    }

    pub fn split_history(&self) -> &[SplitRecord] {
        &self.split_history
    }

    fn validate_against(
        &self,
        predictor: &PartitionTreePredictor,
        options: &LoadOptions,
    ) -> Result<(), LoadError> {
        Self::validate_parts(&self.nodes, &self.split_history, predictor, options)
    }
}

/// Explicit availability error for optional research-only diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchDiagnosticsError {
    NotFitted,
    ResearchDiagnosticsUnavailable,
}

impl Display for ResearchDiagnosticsError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFitted => formatter.write_str("model is not fitted"),
            Self::ResearchDiagnosticsUnavailable => formatter
                .write_str("research diagnostics were not persisted in this production artifact"),
        }
    }
}

impl std::error::Error for ResearchDiagnosticsError {}

/// Complete runtime state of one fitted partition tree.
///
/// The builder [`Tree`] is converted while fitting and is never retained.
#[derive(Debug, Clone)]
pub struct PartitionTreeFittedState {
    predictor: PartitionTreePredictor,
    diagnostics: PartitionTreeDiagnostics,
    research_diagnostics: Option<PartitionResearchDiagnostics>,
}

impl PartitionTreeFittedState {
    pub(super) fn smooth_leaves(&mut self, lambda: f64, reference: crate::ReferenceMeasure) {
        use crate::ReferenceMeasure::*;
        let predictor = &mut self.predictor;
        let total: f64 = match reference {
            Geometric => predictor
                .root_rules
                .iter()
                .filter(|(id, _)| predictor.schema.axes()[*id as usize].role == AxisRole::Target)
                .map(|(_, rule)| rule.volume())
                .product(),
            Empirical => predictor
                .tree
                .leaf_payloads()
                .iter()
                .map(|leaf| leaf.w_xy)
                .sum(),
        };
        for leaf in predictor.tree.leaf_payloads_mut() {
            leaf.smoothed_mass = (lambda > 0.0 && total > 0.0).then(|| {
                let probability = match reference {
                    Geometric => leaf.outcome.target_volume(),
                    Empirical => leaf.w_y,
                } / total;
                probability
                    * crate::loss::regularized_ratio(leaf.w_xy, leaf.w_x * probability, lambda)
            });
        }
    }

    pub(crate) fn validation_scratch_bytes_for_parts(
        predictor: &PartitionTreePredictor,
        include_research: bool,
    ) -> Result<u64, LoadError> {
        let predictor_bytes = PartitionTreePredictor::validation_scratch_bytes_for_parts(
            predictor.schema(),
            predictor.root_rules(),
            predictor.tree(),
        )?;
        let research_bytes = if include_research {
            PartitionResearchDiagnostics::validation_scratch_bytes(predictor)?
        } else {
            0
        };
        Ok(predictor_bytes.saturating_add(research_bytes))
    }

    /// Converts a builder tree into prediction, essential diagnostic, and
    /// optional research state while sharing the caller's schema allocation.
    pub fn try_from_tree_with_shared_schema(
        tree: &Tree,
        schema: Arc<PredictionSchema>,
    ) -> Result<Self, SaveError> {
        let predictor = PartitionTreePredictor::try_from_tree_with_shared_schema(tree, schema)?;
        let diagnostics = PartitionTreeDiagnostics::try_from_tree(tree, predictor.schema())?;
        let research_diagnostics = Some(PartitionResearchDiagnostics::try_from_tree(
            tree, &predictor,
        )?);
        Ok(Self {
            predictor,
            diagnostics,
            research_diagnostics,
        })
    }

    /// Checked construction boundary used by artifact conversion.
    pub fn try_from_parts(
        predictor: PartitionTreePredictor,
        diagnostics: PartitionTreeDiagnostics,
        research_diagnostics: Option<PartitionResearchDiagnostics>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        let state = Self {
            predictor,
            diagnostics,
            research_diagnostics,
        };
        state.validate(options)?;
        Ok(state)
    }

    pub(crate) fn validate(&self, options: &LoadOptions) -> Result<(), LoadError> {
        self.predictor.validate(options)?;
        self.diagnostics.validate(self.predictor.schema())?;
        if let Some(research) = &self.research_diagnostics {
            research.validate_against(&self.predictor, options)?;
        }
        Ok(())
    }

    pub fn predictor(&self) -> &PartitionTreePredictor {
        &self.predictor
    }

    pub fn diagnostics(&self) -> &PartitionTreeDiagnostics {
        &self.diagnostics
    }

    pub fn research_diagnostics(
        &self,
    ) -> Result<&PartitionResearchDiagnostics, ResearchDiagnosticsError> {
        self.research_diagnostics
            .as_ref()
            .ok_or(ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    }

    pub fn has_research_diagnostics(&self) -> bool {
        self.research_diagnostics.is_some()
    }
}

/// Compact fitted state for an ordered partition-forest ensemble.
#[derive(Debug, Clone)]
pub struct PartitionForestFittedState {
    schema: Arc<PredictionSchema>,
    members: Vec<PartitionTreeFittedState>,
}

impl PartitionForestFittedState {
    pub(super) fn smooth_leaves(&mut self, lambda: f64, reference: crate::ReferenceMeasure) {
        for member in &mut self.members {
            member.smooth_leaves(lambda, reference);
        }
    }

    pub(crate) fn validation_scratch_bytes_for_members(
        members: &[PartitionTreeFittedState],
    ) -> Result<u64, LoadError> {
        members.iter().try_fold(0_u64, |total, member| {
            Ok(total.saturating_add(
                PartitionTreeFittedState::validation_scratch_bytes_for_parts(
                    member.predictor(),
                    member.has_research_diagnostics(),
                )?,
            ))
        })
    }

    /// Joins already-compacted members produced by indexed forest workers.
    pub(crate) fn try_from_compact_members(
        schema: Arc<PredictionSchema>,
        members: Vec<PartitionTreeFittedState>,
    ) -> Result<Self, SaveError> {
        if members.is_empty() {
            return Err(SaveError::not_representable(
                "a fitted forest must contain at least one compact member",
            ));
        }
        for (index, member) in members.iter().enumerate() {
            if member.predictor().schema() != schema.as_ref() {
                return Err(SaveError::not_representable(format!(
                    "compact forest member {index} has a mismatched prediction schema"
                )));
            }
        }
        Ok(Self { schema, members })
    }

    /// Checked construction boundary used by artifact conversion.
    pub fn try_from_parts(
        schema: PredictionSchema,
        members: Vec<PartitionTreeFittedState>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        if members.is_empty() {
            return Err(invalid_artifact(
                "forest.members",
                "a fitted forest must contain at least one member",
            ));
        }
        let actual = u64::try_from(members.len()).unwrap_or(u64::MAX);
        if actual > u64::from(options.max_members) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_members),
                actual,
            });
        }
        enforce_allocation_limit(allocation_bytes::<PredictionSchema>(1), options)?;
        let mut state = Self {
            schema: Arc::new(schema),
            members,
        };
        state.validate(options)?;
        Ok(state)
    }

    /// Checked artifact reconstruction that preserves one shared schema
    /// allocation throughout member conversion.
    pub(crate) fn try_from_shared_parts(
        schema: Arc<PredictionSchema>,
        members: Vec<PartitionTreeFittedState>,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        if members.is_empty() {
            return Err(invalid_artifact(
                "forest.members",
                "a fitted forest must contain at least one member",
            ));
        }
        let actual = u64::try_from(members.len()).unwrap_or(u64::MAX);
        if actual > u64::from(options.max_members) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_members),
                actual,
            });
        }
        let mut state = Self { schema, members };
        state.validate(options)?;
        Ok(state)
    }

    pub(crate) fn validate(&mut self, options: &LoadOptions) -> Result<(), LoadError> {
        if self.members.is_empty() {
            return Err(invalid_artifact(
                "forest.members",
                "a fitted forest must contain at least one member",
            ));
        }
        let actual = u64::try_from(self.members.len()).unwrap_or(u64::MAX);
        if actual > u64::from(options.max_members) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_members),
                actual,
            });
        }
        for (index, member) in self.members.iter_mut().enumerate() {
            member.validate(options)?;
            if member.predictor.schema() != self.schema.as_ref() {
                return Err(invalid_artifact(
                    format!("forest.members[{index}].schema"),
                    "member prediction schema does not match the shared forest schema",
                ));
            }
            member.predictor.schema = Arc::clone(&self.schema);
        }
        Ok(())
    }

    pub fn schema(&self) -> &PredictionSchema {
        self.schema.as_ref()
    }

    pub fn members(&self) -> &[PartitionTreeFittedState] {
        &self.members
    }
}

fn validate_research_split_masses(
    history_index: usize,
    record: &SplitRecord,
    nodes: &[ResearchNode],
    role: AxisRole,
) -> Result<(), LoadError> {
    let parent = &nodes[record.parent_index];
    let left = &nodes[record.left_child_index];
    let right = &nodes[record.right_child_index];
    validate_partitioned_mass(history_index, "w_xy", parent.w_xy, left.w_xy, right.w_xy)?;
    match role {
        AxisRole::Feature => {
            validate_partitioned_mass(history_index, "w_x", parent.w_x, left.w_x, right.w_x)?;
            validate_inherited_mass(history_index, "left.w_y", parent.w_y, left.w_y)?;
            validate_inherited_mass(history_index, "right.w_y", parent.w_y, right.w_y)
        }
        AxisRole::Target => {
            validate_partitioned_mass(history_index, "w_y", parent.w_y, left.w_y, right.w_y)?;
            validate_inherited_mass(history_index, "left.w_x", parent.w_x, left.w_x)?;
            validate_inherited_mass(history_index, "right.w_x", parent.w_x, right.w_x)
        }
    }
}

fn validate_partitioned_mass(
    history_index: usize,
    name: &str,
    parent: f64,
    left: f64,
    right: f64,
) -> Result<(), LoadError> {
    let children = left + right;
    if !research_masses_close(parent, children) {
        return Err(invalid_artifact(
            format!("research.split_history[{history_index}].{name}"),
            format!("parent mass {parent} does not equal child mass sum {children}"),
        ));
    }
    Ok(())
}

fn validate_inherited_mass(
    history_index: usize,
    name: &str,
    parent: f64,
    child: f64,
) -> Result<(), LoadError> {
    if !research_masses_close(parent, child) {
        return Err(invalid_artifact(
            format!("research.split_history[{history_index}].{name}"),
            format!("inherited child mass {child} does not equal parent mass {parent}"),
        ));
    }
    Ok(())
}

fn research_masses_close(left: f64, right: f64) -> bool {
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    if left == right {
        return true;
    }
    research_mass_tolerance(left, right).is_some_and(|tolerance| (left - right).abs() <= tolerance)
}

fn research_mass_tolerance(left: f64, right: f64) -> Option<f64> {
    // For naive summation of `n` positive terms, the standard forward-error
    // bound is gamma_n = n*u/(1-n*u), where u is binary64 unit roundoff.
    // Parent and child masses are accumulated independently, and the two
    // child masses are added once more here. Four gamma_n leaves headroom for
    // both summations, that final addition, and expressing the bound in terms
    // of the observed rather than exact mass. The repository's default
    // collection ceiling defines the supported summation scale. It is not
    // widened by caller options because diagnostics do not retain the actual
    // number of training terms that formed each mass.
    const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
    const INDEPENDENT_SUM_FACTOR: f64 = 4.0;
    let terms = LoadOptions::default().max_collection_items as f64;
    let accumulated_roundoff = terms * UNIT_ROUNDOFF;
    if !accumulated_roundoff.is_finite() || accumulated_roundoff >= 1.0 {
        return None;
    }
    let gamma = accumulated_roundoff / (1.0 - accumulated_roundoff);
    let scale = left.abs().max(right.abs());
    let relative = INDEPENDENT_SUM_FACTOR * gamma * scale;
    // Gradual underflow makes one minimum subnormal per addition a
    // conservative absolute companion to the normal-range relative bound.
    let absolute = INDEPENDENT_SUM_FACTOR * terms * f64::from_bits(1);
    let tolerance = relative + absolute;
    tolerance.is_finite().then_some(tolerance)
}

fn compact_cell_rules(
    cell: &crate::cell::Cell,
    schema: &PredictionSchema,
) -> Result<Vec<(AxisId, CompactRule)>, SaveError> {
    schema
        .axes()
        .iter()
        .enumerate()
        .filter_map(|(axis_index, axis)| {
            cell.get_rule(&axis.name).map(|rule| {
                Ok((
                    AxisId::try_from(axis_index).map_err(SaveError::not_representable)?,
                    CompactRule::try_from_dyn_rule(rule)?,
                ))
            })
        })
        .collect()
}

fn compact_root_rules(
    cell: &crate::cell::Cell,
    schema: &PredictionSchema,
) -> Result<Vec<(AxisId, CompactRule)>, SaveError> {
    let mut rules = Vec::new();
    rules
        .try_reserve_exact(schema.axes().len())
        .map_err(|_| SaveError::not_representable("unable to allocate root-rule snapshot"))?;
    for (axis_index, axis) in schema.axes().iter().enumerate() {
        let rule = cell.get_rule(&axis.name).ok_or_else(|| {
            SaveError::not_representable(format!(
                "builder root is missing schema axis {:?}",
                axis.name
            ))
        })?;
        rules.push((
            AxisId::try_from(axis_index).map_err(SaveError::not_representable)?,
            CompactRule::try_from_dyn_rule(rule)?,
        ));
    }
    Ok(rules)
}

fn validate_root_rules(
    rules: &[(AxisId, CompactRule)],
    schema: &PredictionSchema,
) -> Result<(), LoadError> {
    if rules.len() != schema.axes().len() {
        return Err(invalid_artifact(
            "partition_predictor.root_rules",
            format!(
                "root rule count {} does not match schema axis count {}",
                rules.len(),
                schema.axes().len()
            ),
        ));
    }
    for (index, (axis_id, rule)) in rules.iter().enumerate() {
        if usize::try_from(*axis_id).ok() != Some(index) {
            return Err(invalid_artifact(
                format!("partition_predictor.root_rules[{index}].axis"),
                "root axis IDs must equal canonical schema positions",
            ));
        }
        let axis = schema.axis(*axis_id).ok_or_else(|| {
            invalid_artifact(
                format!("partition_predictor.root_rules[{index}].axis"),
                format!("axis ID {axis_id} is out of bounds"),
            )
        })?;
        rule.validate_for_axis(
            axis,
            &format!("partition_predictor.root_rules[{index}].rule"),
        )?;
        if !is_full_domain_rule(rule) {
            return Err(invalid_artifact(
                format!("partition_predictor.root_rules[{index}].rule"),
                "root rule must equal its complete fitted domain",
            ));
        }
    }
    Ok(())
}

fn validate_leaf_outcomes(
    schema: &PredictionSchema,
    root_rules: &[(AxisId, CompactRule)],
    tree: &CompactTree<PartitionLeaf>,
    options: &LoadOptions,
) -> Result<(), LoadError> {
    walk_compact_paths(
        schema,
        root_rules,
        tree,
        Some(options),
        |node_id, _, _, path| {
            let Some(leaf) = tree.leaf_payload(node_id) else {
                return Ok(());
            };
            for (axis_id, actual) in leaf.outcome.rules() {
                let axis = usize::try_from(*axis_id).map_err(|_| {
                    invalid_artifact(
                        format!("partition_predictor.leaf[{node_id}].outcome"),
                        format!("axis ID {axis_id} cannot be indexed"),
                    )
                })?;
                let expected = path.get(axis).ok_or_else(|| {
                    invalid_artifact(
                        format!("partition_predictor.leaf[{node_id}].outcome"),
                        format!("axis ID {axis_id} is out of bounds"),
                    )
                })?;
                if !compact_rules_exact(actual, expected) {
                    return Err(invalid_artifact(
                        format!("partition_predictor.leaf[{node_id}].outcome.axis[{axis_id}]"),
                        "leaf target rule does not match the rule propagated through compact topology",
                    ));
                }
            }
            Ok(())
        },
    )
}

enum PathEvent {
    Visit {
        node: NodeId,
        parent: Option<NodeId>,
        depth: u32,
    },
    SetAndVisit {
        axis: usize,
        rule: CompactRule,
        node: NodeId,
        parent: NodeId,
        depth: u32,
    },
    Restore {
        axis: usize,
        rule: CompactRule,
    },
}

fn walk_compact_paths<L>(
    schema: &PredictionSchema,
    root_rules: &[(AxisId, CompactRule)],
    tree: &CompactTree<L>,
    options: Option<&LoadOptions>,
    mut visit: impl FnMut(NodeId, Option<NodeId>, u32, &[CompactRule]) -> Result<(), LoadError>,
) -> Result<(), LoadError> {
    validate_root_rules(root_rules, schema)?;
    let capacity = tree.nodes().len().checked_mul(3).ok_or_else(|| {
        invalid_artifact(
            "partition_predictor.path",
            "path traversal capacity overflow",
        )
    })?;
    if let Some(options) = options {
        let validation_scratch = compact_path_validation_scratch_bytes(root_rules, tree)?;
        enforce_allocation_limit(validation_scratch, options)?;
    }
    let mut path = Vec::new();
    path.try_reserve_exact(root_rules.len()).map_err(|_| {
        invalid_artifact(
            "partition_predictor.path",
            "unable to allocate current path",
        )
    })?;
    for (index, (_, rule)) in root_rules.iter().enumerate() {
        path.push(rule.try_clone_runtime(&format!("partition_predictor.root_rules[{index}]"))?);
    }

    let mut stack = Vec::new();
    stack.try_reserve_exact(capacity).map_err(|_| {
        invalid_artifact(
            "partition_predictor.path",
            "unable to allocate bounded path traversal stack",
        )
    })?;
    stack.push(PathEvent::Visit {
        node: 0,
        parent: None,
        depth: 0,
    });

    while let Some(event) = stack.pop() {
        match event {
            PathEvent::Visit {
                node: node_id,
                parent,
                depth,
            } => {
                let node_index = usize::try_from(node_id).map_err(|_| {
                    invalid_artifact(
                        "partition_predictor.path",
                        format!("node ID {node_id} cannot be indexed"),
                    )
                })?;
                let node = tree.nodes().get(node_index).ok_or_else(|| {
                    invalid_artifact(
                        "partition_predictor.path",
                        format!("node ID {node_id} is out of bounds"),
                    )
                })?;
                visit(node_id, parent, depth, &path)?;
                if let CompactNode::Split {
                    axis,
                    rule,
                    left,
                    right,
                } = node
                {
                    let axis_index = usize::try_from(*axis).map_err(|_| {
                        invalid_artifact(
                            format!("tree.nodes[{node_id}].axis"),
                            format!("axis ID {axis} cannot be indexed"),
                        )
                    })?;
                    let parent = path.get(axis_index).ok_or_else(|| {
                        invalid_artifact(
                            format!("tree.nodes[{node_id}].axis"),
                            format!("axis ID {axis} is out of bounds"),
                        )
                    })?;
                    let right_rule = checked_right_child_rule(
                        parent,
                        rule,
                        &format!("tree.nodes[{node_id}].rule"),
                    )?;
                    let left_rule =
                        rule.try_clone_runtime(&format!("tree.nodes[{node_id}].rule"))?;
                    let previous = std::mem::replace(&mut path[axis_index], left_rule);
                    let child_depth = depth.checked_add(1).ok_or_else(|| {
                        invalid_artifact(
                            format!("tree.nodes[{node_id}]"),
                            "tree depth exceeds u32::MAX",
                        )
                    })?;
                    stack.push(PathEvent::Restore {
                        axis: axis_index,
                        rule: previous,
                    });
                    stack.push(PathEvent::SetAndVisit {
                        axis: axis_index,
                        rule: right_rule,
                        node: *right,
                        parent: node_id,
                        depth: child_depth,
                    });
                    stack.push(PathEvent::Visit {
                        node: *left,
                        parent: Some(node_id),
                        depth: child_depth,
                    });
                }
            }
            PathEvent::SetAndVisit {
                axis,
                rule,
                node,
                parent,
                depth,
            } => {
                path[axis] = rule;
                stack.push(PathEvent::Visit {
                    node,
                    parent: Some(parent),
                    depth,
                });
            }
            PathEvent::Restore { axis, rule } => path[axis] = rule,
        }
    }
    Ok(())
}

fn compact_path_validation_scratch_bytes<L>(
    root_rules: &[(AxisId, CompactRule)],
    tree: &CompactTree<L>,
) -> Result<u64, LoadError> {
    let capacity = tree.nodes().len().checked_mul(3).ok_or_else(|| {
        invalid_artifact(
            "partition_predictor.path",
            "path traversal capacity overflow",
        )
    })?;
    let categorical_heap = root_rules
        .iter()
        .map(|(_, rule)| categorical_rule_bytes(rule, 1))
        .chain(tree.nodes().iter().filter_map(|node| match node {
            CompactNode::Split { rule, .. } => Some(categorical_rule_bytes(rule, 3)),
            CompactNode::Leaf { .. } => None,
        }))
        .fold(0_u64, u64::saturating_add);
    Ok(allocation_bytes::<CompactRule>(root_rules.len())
        .saturating_add(allocation_bytes::<PathEvent>(capacity))
        .saturating_add(categorical_heap))
}

fn validate_compact_path(
    path: &[(AxisId, CompactRule)],
    schema: &PredictionSchema,
    base: &str,
) -> Result<(), LoadError> {
    if path.len() != schema.axes().len() {
        return Err(invalid_artifact(
            base,
            format!(
                "path rule count {} does not match schema axis count {}",
                path.len(),
                schema.axes().len()
            ),
        ));
    }
    for (index, (axis_id, rule)) in path.iter().enumerate() {
        if usize::try_from(*axis_id).ok() != Some(index) {
            return Err(invalid_artifact(
                format!("{base}[{index}].axis"),
                "path axis IDs must equal canonical schema positions",
            ));
        }
        let axis = schema.axis(*axis_id).ok_or_else(|| {
            invalid_artifact(
                format!("{base}[{index}].axis"),
                format!("axis ID {axis_id} is out of bounds"),
            )
        })?;
        rule.validate_for_axis(axis, &format!("{base}[{index}].rule"))?;
    }
    Ok(())
}

fn compact_paths_exact(actual: &[(AxisId, CompactRule)], expected: &[CompactRule]) -> bool {
    actual.len() == expected.len()
        && actual.iter().enumerate().all(|(index, (axis, rule))| {
            usize::try_from(*axis).ok() == Some(index)
                && compact_rules_exact(rule, &expected[index])
        })
}

fn try_filled_owned<T: Clone>(len: usize, value: T, path: &str) -> Result<Vec<T>, LoadError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        invalid_artifact(path, format!("unable to allocate {len} validation entries"))
    })?;
    values.resize(len, value);
    Ok(values)
}

fn categorical_rule_bytes(rule: &CompactRule, domain_multiplier: u64) -> u64 {
    let CompactRule::Categorical {
        accepted, domain, ..
    } = rule
    else {
        return 0;
    };
    allocation_bytes::<u32>(accepted.len())
        .saturating_add(allocation_bytes::<u32>(domain.len()).saturating_mul(domain_multiplier))
}

fn allocation_bytes<T>(len: usize) -> u64 {
    u64::try_from(len)
        .unwrap_or(u64::MAX)
        .checked_mul(u64::try_from(std::mem::size_of::<T>()).unwrap_or(u64::MAX))
        .unwrap_or(u64::MAX)
}

fn enforce_allocation_limit(actual: u64, options: &LoadOptions) -> Result<(), LoadError> {
    if actual > options.max_allocated_bytes {
        return Err(LoadError::SizeLimitExceeded {
            limit: options.max_allocated_bytes,
            actual,
        });
    }
    Ok(())
}

fn compact_rules_exact(left: &CompactRule, right: &CompactRule) -> bool {
    match (left, right) {
        (
            CompactRule::Continuous {
                low: left_low,
                high: left_high,
                lower_closed: left_lower,
                upper_closed: left_upper,
                domain_low: left_domain_low,
                domain_high: left_domain_high,
                accept_none: left_none,
            },
            CompactRule::Continuous {
                low: right_low,
                high: right_high,
                lower_closed: right_lower,
                upper_closed: right_upper,
                domain_low: right_domain_low,
                domain_high: right_domain_high,
                accept_none: right_none,
            },
        ) => {
            left_low.to_bits() == right_low.to_bits()
                && left_high.to_bits() == right_high.to_bits()
                && left_lower == right_lower
                && left_upper == right_upper
                && left_domain_low.to_bits() == right_domain_low.to_bits()
                && left_domain_high.to_bits() == right_domain_high.to_bits()
                && left_none == right_none
        }
        (
            CompactRule::QuantizedContinuous {
                low_index: left_low,
                high_index: left_high,
                lower_closed: left_lower,
                upper_closed: left_upper,
                resolution: left_resolution,
                domain_low_index: left_domain_low,
                domain_high_index: left_domain_high,
                accept_none: left_none,
            },
            CompactRule::QuantizedContinuous {
                low_index: right_low,
                high_index: right_high,
                lower_closed: right_lower,
                upper_closed: right_upper,
                resolution: right_resolution,
                domain_low_index: right_domain_low,
                domain_high_index: right_domain_high,
                accept_none: right_none,
            },
        ) => {
            left_low == right_low
                && left_high == right_high
                && left_lower == right_lower
                && left_upper == right_upper
                && left_resolution.to_bits() == right_resolution.to_bits()
                && left_domain_low == right_domain_low
                && left_domain_high == right_domain_high
                && left_none == right_none
        }
        _ => left == right,
    }
}

fn checked_right_child_rule(
    parent: &CompactRule,
    left: &CompactRule,
    path: &str,
) -> Result<CompactRule, LoadError> {
    let invalid = || {
        invalid_artifact(
            path,
            "split rule is not an exact left partition of its parent rule",
        )
    };
    match (parent, left) {
        (
            CompactRule::Continuous {
                low: parent_low,
                high: parent_high,
                lower_closed: parent_lower_closed,
                upper_closed: parent_upper_closed,
                domain_low,
                domain_high,
                accept_none: parent_accept_none,
            },
            CompactRule::Continuous {
                low: left_low,
                high: left_high,
                lower_closed: left_lower_closed,
                upper_closed: left_upper_closed,
                domain_low: left_domain_low,
                domain_high: left_domain_high,
                accept_none: left_accept_none,
            },
        ) if parent_low.to_bits() == left_low.to_bits()
            && parent_lower_closed == left_lower_closed
            && !left_upper_closed
            && domain_low.to_bits() == left_domain_low.to_bits()
            && domain_high.to_bits() == left_domain_high.to_bits()
            && *left_high > *parent_low
            && *left_high < *parent_high
            && (!left_accept_none || *parent_accept_none) =>
        {
            Ok(CompactRule::Continuous {
                low: *left_high,
                high: *parent_high,
                lower_closed: true,
                upper_closed: *parent_upper_closed,
                domain_low: *domain_low,
                domain_high: *domain_high,
                accept_none: *parent_accept_none && !left_accept_none,
            })
        }
        (
            CompactRule::Categorical {
                accepted: parent_accepted,
                domain,
                accept_none: parent_accept_none,
            },
            CompactRule::Categorical {
                accepted: left_accepted,
                domain: left_domain,
                accept_none: left_accept_none,
            },
        ) if domain == left_domain
            && !left_accepted.is_empty()
            && left_accepted.len() < parent_accepted.len()
            && left_accepted
                .iter()
                .all(|id| parent_accepted.binary_search(id).is_ok())
            && (!left_accept_none || *parent_accept_none) =>
        {
            let mut accepted = Vec::new();
            accepted
                .try_reserve_exact(parent_accepted.len() - left_accepted.len())
                .map_err(|_| {
                    invalid_artifact(path, "unable to allocate categorical right-child rule")
                })?;
            accepted.extend(
                parent_accepted
                    .iter()
                    .copied()
                    .filter(|id| left_accepted.binary_search(id).is_err()),
            );
            let mut domain_copy = Vec::new();
            domain_copy.try_reserve_exact(domain.len()).map_err(|_| {
                invalid_artifact(path, "unable to allocate categorical child domain")
            })?;
            domain_copy.extend_from_slice(domain);
            Ok(CompactRule::Categorical {
                accepted: accepted.into_boxed_slice(),
                domain: domain_copy.into_boxed_slice(),
                accept_none: *parent_accept_none && !left_accept_none,
            })
        }
        (
            CompactRule::Integer {
                low: parent_low,
                high: parent_high,
                domain_low,
                domain_high,
                accept_none: parent_accept_none,
            },
            CompactRule::Integer {
                low: left_low,
                high: left_high,
                domain_low: left_domain_low,
                domain_high: left_domain_high,
                accept_none: left_accept_none,
            },
        ) if parent_low == left_low
            && domain_low == left_domain_low
            && domain_high == left_domain_high
            && left_high < parent_high
            && (!left_accept_none || *parent_accept_none) =>
        {
            Ok(CompactRule::Integer {
                low: left_high.checked_add(1).ok_or_else(&invalid)?,
                high: *parent_high,
                domain_low: *domain_low,
                domain_high: *domain_high,
                accept_none: *parent_accept_none && !left_accept_none,
            })
        }
        (
            CompactRule::QuantizedContinuous {
                low_index: parent_low,
                high_index: parent_high,
                lower_closed: parent_lower_closed,
                upper_closed: parent_upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none: parent_accept_none,
            },
            CompactRule::QuantizedContinuous {
                low_index: left_low,
                high_index: left_high,
                lower_closed: left_lower_closed,
                upper_closed: left_upper_closed,
                resolution: left_resolution,
                domain_low_index: left_domain_low,
                domain_high_index: left_domain_high,
                accept_none: left_accept_none,
            },
        ) if parent_low == left_low
            && parent_lower_closed == left_lower_closed
            && !left_upper_closed
            && resolution.to_bits() == left_resolution.to_bits()
            && domain_low_index == left_domain_low
            && domain_high_index == left_domain_high
            && left_high <= parent_high
            && (!left_accept_none || *parent_accept_none) =>
        {
            let right = CompactRule::QuantizedContinuous {
                low_index: *left_high,
                high_index: *parent_high,
                lower_closed: true,
                upper_closed: *parent_upper_closed,
                resolution: *resolution,
                domain_low_index: *domain_low_index,
                domain_high_index: *domain_high_index,
                accept_none: *parent_accept_none && !left_accept_none,
            };
            if left.volume() <= 0.0 || right.volume() <= 0.0 {
                return Err(invalid());
            }
            Ok(right)
        }
        _ => Err(invalid()),
    }
}

fn is_full_domain_rule(rule: &CompactRule) -> bool {
    match rule {
        CompactRule::Continuous {
            low,
            high,
            lower_closed,
            upper_closed,
            domain_low,
            domain_high,
            accept_none,
        } => {
            low.to_bits() == domain_low.to_bits()
                && high.to_bits() == domain_high.to_bits()
                && *lower_closed
                && *upper_closed
                && *accept_none
        }
        CompactRule::Categorical {
            accepted,
            domain,
            accept_none,
        } => accepted == domain && *accept_none,
        CompactRule::Integer {
            low,
            high,
            domain_low,
            domain_high,
            accept_none,
        } => low == domain_low && high == domain_high && *accept_none,
        CompactRule::QuantizedContinuous {
            low_index,
            high_index,
            lower_closed,
            upper_closed,
            resolution,
            domain_low_index,
            domain_high_index,
            accept_none,
        } => {
            let _ = resolution;
            low_index == domain_low_index
                && high_index == domain_high_index
                && *lower_closed
                && *upper_closed
                && *accept_none
        }
    }
}

fn invalid_artifact(path: impl Into<String>, reason: impl Into<String>) -> LoadError {
    LoadError::InvalidArtifact {
        path: path.into(),
        reason: reason.into(),
    }
}

pub(crate) fn validate_dtype_overrides_against_schema(
    overrides: &HashMap<String, LogicalDType>,
    schema: &PredictionSchema,
) -> Result<(), LoadError> {
    validate_dtype_overrides_against_schema_with_axis_probe(overrides, schema, || {})
}

fn validate_dtype_overrides_against_schema_with_axis_probe<F>(
    overrides: &HashMap<String, LogicalDType>,
    schema: &PredictionSchema,
    mut axis_probe: F,
) -> Result<(), LoadError>
where
    F: FnMut(),
{
    let mut matched_keys = 0_usize;
    for axis in schema.axes() {
        axis_probe();
        match overrides.get(axis.name.as_str()) {
            Some(configured_dtype) => {
                matched_keys += 1;
                if axis.dtype != *configured_dtype {
                    return Err(invalid_artifact(
                        format!("params.dtype_overrides.{}", axis.name),
                        format!(
                            "configured dtype {:?} disagrees with fitted dtype {:?}",
                            configured_dtype, axis.dtype
                        ),
                    ));
                }
            }
            None => {}
        }
    }
    if matched_keys != overrides.len() {
        return Err(invalid_artifact(
            "params.dtype_overrides",
            format!(
                "{} configured dtype override key(s) have no fitted schema axis",
                overrides.len() - matched_keys
            ),
        ));
    }
    Ok(())
}

fn load_as_prediction(error: LoadError) -> PredictError {
    invalid_prediction(error.to_string())
}

fn invalid_prediction(reason: impl Into<String>) -> PredictError {
    PredictError::InvalidInput(reason.into())
}

#[cfg(test)]
mod linear_lookup_tests {
    use super::*;
    use crate::predict::AxisSpec;

    fn axis(name: String, dtype: LogicalDType) -> AxisSpec {
        AxisSpec {
            name,
            role: AxisRole::Feature,
            dtype,
            categories: Box::new([]),
        }
    }

    #[test]
    fn dtype_override_validation_probes_each_schema_axis_once() {
        const AXIS_COUNT: usize = 4_096;
        let axes = (0..AXIS_COUNT)
            .map(|index| axis(format!("axis_{index}"), LogicalDType::Continuous))
            .collect::<Vec<_>>();
        let overrides = axes
            .iter()
            .map(|axis| (axis.name.clone(), LogicalDType::Continuous))
            .collect::<HashMap<_, _>>();
        let schema = PredictionSchema::try_from_axes(axes, &LoadOptions::default()).unwrap();
        let mut axis_probes = 0_usize;

        validate_dtype_overrides_against_schema_with_axis_probe(&overrides, &schema, || {
            axis_probes += 1
        })
        .unwrap();

        assert_eq!(axis_probes, AXIS_COUNT);
    }

    #[test]
    fn dtype_override_validation_handles_late_matches_mismatches_and_unknown_keys() {
        let quantized = LogicalDType::quantized_continuous(0.5).unwrap();
        let schema = PredictionSchema::try_from_axes(
            vec![
                axis("first".to_string(), LogicalDType::Continuous),
                axis("middle".to_string(), LogicalDType::Integer),
                axis("late".to_string(), quantized),
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        let valid = HashMap::from([("late".to_string(), quantized)]);
        assert!(validate_dtype_overrides_against_schema(&valid, &schema).is_ok());

        let mismatched = HashMap::from([(
            "late".to_string(),
            LogicalDType::quantized_continuous(0.25).unwrap(),
        )]);
        assert!(validate_dtype_overrides_against_schema(&mismatched, &schema).is_err());

        let with_unknown = HashMap::from([
            ("late".to_string(), quantized),
            ("unknown".to_string(), LogicalDType::Categorical),
        ]);
        assert!(validate_dtype_overrides_against_schema(&with_unknown, &schema).is_err());
    }

    #[test]
    fn canonical_root_rule_resolution_probes_only_the_requested_late_axis() {
        const AXIS_COUNT: usize = 4_096;
        let mut rules = (0..AXIS_COUNT)
            .map(|index| {
                (
                    AxisId::try_from(index).unwrap(),
                    CompactRule::Continuous {
                        low: 0.0,
                        high: 1.0,
                        lower_closed: true,
                        upper_closed: true,
                        domain_low: 0.0,
                        domain_high: 1.0,
                        accept_none: true,
                    },
                )
            })
            .collect::<Vec<_>>();
        rules[AXIS_COUNT - 1].1 = CompactRule::Categorical {
            accepted: vec![0, 2, 4].into_boxed_slice(),
            domain: vec![0, 2, 4].into_boxed_slice(),
            accept_none: true,
        };
        let late_axis = AxisId::try_from(AXIS_COUNT - 1).unwrap();
        let mut probes = 0_usize;

        let rule = canonical_root_rule_with_probe(&rules, late_axis, || probes += 1).unwrap();

        assert!(matches!(rule, CompactRule::Categorical { .. }));
        assert_eq!(probes, 1);

        rules[AXIS_COUNT - 1].0 = 0;
        assert!(matches!(
            canonical_root_rule_with_probe(&rules, late_axis, || {}),
            Err(PredictError::InvalidInput(_))
        ));
    }
}
