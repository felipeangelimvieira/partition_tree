//! Immutable shared compact-tree DTOs for model schema version 0.

use std::{any::TypeId, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    BalancedLogLoss, ConditionalLogLoss, LogicalDType, LossFunc, MeanIntegratedSquaredError,
    QuantizedContinuousSpec, SplitObjective, XSplitBackend,
    estimators::{
        FeatureImportances, PartitionLeaf, PartitionResearchDiagnostics, PartitionTreeDiagnostics,
        PartitionTreeFittedState, PartitionTreePredictor, ResearchNode,
    },
    predict::{
        AxisRole, AxisSpec, CompactNode, CompactRule, CompactTree, OutcomeRegion, PredictionSchema,
    },
    split_result::SplitKind,
    tree::SplitRecord,
};

use super::super::{
    LoadError, LoadOptions, SaveError,
    extension::ExtensionComponentV0,
    model::invalid_artifact,
    wire::{LoadBudget, WireString, WireVec},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LossSpecV0 {
    DefaultConditional,
    ConditionalLogLoss,
    BalancedLogLoss,
    MeanIntegratedSquaredError,
    SplitObjectiveNll,
    SplitObjectiveMise,
    SplitObjectiveSkewKl { weight: f64 },
    SplitObjectiveJensenShannon,
    SplitObjectiveHellinger,
}

impl LossSpecV0 {
    pub(crate) fn try_from_runtime(loss: Option<&dyn LossFunc>) -> Result<Self, SaveError> {
        let Some(loss) = loss else {
            return Ok(Self::DefaultConditional);
        };
        let concrete_type = loss.type_id();
        if concrete_type == TypeId::of::<SplitObjective>() {
            let objective = loss.split_objective().ok_or_else(|| {
                SaveError::not_representable(
                    "exact SplitObjective loss did not expose its objective value",
                )
            })?;
            return match objective {
                SplitObjective::Nll => Ok(Self::SplitObjectiveNll),
                SplitObjective::Mise => Ok(Self::SplitObjectiveMise),
                SplitObjective::SkewKl { weight } => {
                    objective.validate().map_err(SaveError::not_representable)?;
                    Ok(Self::SplitObjectiveSkewKl { weight })
                }
                SplitObjective::JensenShannon => Ok(Self::SplitObjectiveJensenShannon),
                SplitObjective::Hellinger => Ok(Self::SplitObjectiveHellinger),
            };
        }
        if concrete_type == TypeId::of::<ConditionalLogLoss>() {
            return Ok(Self::ConditionalLogLoss);
        }
        if concrete_type == TypeId::of::<BalancedLogLoss>() {
            return Ok(Self::BalancedLogLoss);
        }
        if concrete_type == TypeId::of::<MeanIntegratedSquaredError>() {
            return Ok(Self::MeanIntegratedSquaredError);
        }
        Err(SaveError::not_representable(
            "custom or unrecognized loss has no registered V0 artifact extension",
        ))
    }

    pub(crate) fn into_runtime(
        self,
        budget: &mut LoadBudget,
    ) -> Result<Option<Box<dyn LossFunc>>, LoadError> {
        if !matches!(self, Self::DefaultConditional) {
            budget.charge_items::<SplitObjective>(1)?;
        }
        let loss: Option<Box<dyn LossFunc>> = match self {
            Self::DefaultConditional => None,
            Self::ConditionalLogLoss => Some(Box::new(ConditionalLogLoss)),
            Self::BalancedLogLoss => Some(Box::new(BalancedLogLoss)),
            Self::MeanIntegratedSquaredError => Some(Box::new(MeanIntegratedSquaredError)),
            Self::SplitObjectiveNll => Some(Box::new(SplitObjective::Nll)),
            Self::SplitObjectiveMise => Some(Box::new(SplitObjective::Mise)),
            Self::SplitObjectiveSkewKl { weight } => {
                let objective = SplitObjective::SkewKl { weight };
                objective
                    .validate()
                    .map_err(|reason| invalid_artifact("params.loss.skew_kl.weight", reason))?;
                Some(Box::new(objective))
            }
            Self::SplitObjectiveJensenShannon => Some(Box::new(SplitObjective::JensenShannon)),
            Self::SplitObjectiveHellinger => Some(Box::new(SplitObjective::Hellinger)),
        };
        Ok(loss)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum XSplitBackendV0 {
    Exact,
    Histogram,
}

impl From<XSplitBackend> for XSplitBackendV0 {
    fn from(value: XSplitBackend) -> Self {
        match value {
            XSplitBackend::Exact => Self::Exact,
            XSplitBackend::Histogram => Self::Histogram,
        }
    }
}

impl From<XSplitBackendV0> for XSplitBackend {
    fn from(value: XSplitBackendV0) -> Self {
        match value {
            XSplitBackendV0::Exact => Self::Exact,
            XSplitBackendV0::Histogram => Self::Histogram,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DTypeOverrideV0 {
    name: WireString,
    dtype: LogicalDTypeV0,
}

pub(crate) fn dtype_overrides_from_runtime(
    overrides: &std::collections::HashMap<String, LogicalDType>,
) -> Result<WireVec<DTypeOverrideV0>, SaveError> {
    let mut entries = save_vec(overrides.len(), "dtype override sort keys")?;
    entries.extend(overrides.iter());
    entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
    let mut output = save_vec(entries.len(), "dtype overrides")?;
    output.extend(entries.into_iter().map(|(name, dtype)| DTypeOverrideV0 {
        name: WireString::from(name.clone()),
        dtype: (*dtype).into(),
    }));
    Ok(output.into())
}

pub(crate) fn dtype_overrides_into_runtime(
    overrides: WireVec<DTypeOverrideV0>,
    options: &LoadOptions,
    budget: &mut LoadBudget,
) -> Result<std::collections::HashMap<String, LogicalDType>, LoadError> {
    let override_count = u64::try_from(overrides.len()).unwrap_or(u64::MAX);
    if override_count > options.max_collection_items {
        return Err(LoadError::SizeLimitExceeded {
            limit: options.max_collection_items,
            actual: override_count,
        });
    }
    for (index, entry) in overrides.iter().enumerate() {
        if index > 0 && overrides[index - 1].name >= entry.name {
            return Err(invalid_artifact(
                format!("params.dtype_overrides[{index}].name"),
                "dtype overrides must be duplicate-free and strictly sorted by name",
            ));
        }
        entry
            .dtype
            .into_runtime(&format!("params.dtype_overrides[{index}].dtype"))?;
    }
    // Hashbrown's table uses a power-of-two bucket array plus control bytes.
    // Four requested entry slots per value plus four small-table slots is a
    // conservative bound across load-factor rounding, including tiny maps.
    let override_len = u64::try_from(overrides.len()).unwrap_or(u64::MAX);
    let table_slots = if override_len == 0 {
        0
    } else {
        override_len.saturating_mul(4).saturating_add(4)
    };
    let map_bytes = table_slots
        .saturating_mul(
            u64::try_from(std::mem::size_of::<(String, LogicalDType)>()).unwrap_or(u64::MAX),
        )
        .saturating_add(table_slots);
    budget.charge_bytes(map_bytes)?;
    let mut output = std::collections::HashMap::new();
    output.try_reserve(overrides.len()).map_err(|_| {
        invalid_artifact(
            "params.dtype_overrides",
            "unable to allocate dtype override map",
        )
    })?;
    for (index, entry) in overrides.into_inner().into_iter().enumerate() {
        let name = entry.name.into_inner();
        let dtype = entry
            .dtype
            .into_runtime(&format!("params.dtype_overrides[{index}].dtype"))?;
        output.insert(name, dtype);
    }
    Ok(output)
}

pub(crate) fn validate_partition_float_params(
    boundaries_expansion_factor: f64,
    min_samples_xy: f64,
    min_samples_x: f64,
    min_samples_y: f64,
    min_gain: f64,
    min_volume_fraction: f64,
    min_samples_split: f64,
    row_subsampling_per_tree: Option<f64>,
    col_subsample_per_node: Option<f64>,
) -> Result<(), String> {
    for (name, value) in [
        ("boundaries_expansion_factor", boundaries_expansion_factor),
        ("min_samples_xy", min_samples_xy),
        ("min_samples_x", min_samples_x),
        ("min_samples_y", min_samples_y),
        ("min_samples_split", min_samples_split),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(format!("{name} must be finite and non-negative"));
        }
    }
    if !min_gain.is_finite() {
        return Err("min_gain must be finite".into());
    }
    if !min_volume_fraction.is_finite() || !(0.0..=1.0).contains(&min_volume_fraction) {
        return Err("min_volume_fraction must be finite and lie in [0, 1]".into());
    }
    for (name, value) in [
        ("row_subsampling_per_tree", row_subsampling_per_tree),
        ("col_subsample_per_node", col_subsample_per_node),
    ] {
        if value.is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0) {
            return Err(format!("{name} must be finite and lie in (0, 1]"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum AxisRoleV0 {
    Feature,
    Target,
}

impl From<AxisRole> for AxisRoleV0 {
    fn from(value: AxisRole) -> Self {
        match value {
            AxisRole::Feature => Self::Feature,
            AxisRole::Target => Self::Target,
        }
    }
}

impl From<AxisRoleV0> for AxisRole {
    fn from(value: AxisRoleV0) -> Self {
        match value {
            AxisRoleV0::Feature => Self::Feature,
            AxisRoleV0::Target => Self::Target,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum LogicalDTypeV0 {
    Continuous,
    Categorical,
    Integer,
    QuantizedContinuous { resolution: f64 },
}

impl From<LogicalDType> for LogicalDTypeV0 {
    fn from(value: LogicalDType) -> Self {
        match value {
            LogicalDType::Continuous => Self::Continuous,
            LogicalDType::Categorical => Self::Categorical,
            LogicalDType::Integer => Self::Integer,
            LogicalDType::QuantizedContinuous(spec) => Self::QuantizedContinuous {
                resolution: spec.resolution(),
            },
        }
    }
}

impl LogicalDTypeV0 {
    pub(crate) fn into_runtime(self, path: &str) -> Result<LogicalDType, LoadError> {
        match self {
            Self::Continuous => Ok(LogicalDType::Continuous),
            Self::Categorical => Ok(LogicalDType::Categorical),
            Self::Integer => Ok(LogicalDType::Integer),
            Self::QuantizedContinuous { resolution } => QuantizedContinuousSpec::new(resolution)
                .map(LogicalDType::QuantizedContinuous)
                .map_err(|reason| invalid_artifact(path, reason)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AxisV0 {
    name: WireString,
    role: AxisRoleV0,
    dtype: LogicalDTypeV0,
    categories: WireVec<WireString>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PredictionSchemaV0 {
    axes: WireVec<AxisV0>,
}

impl PredictionSchemaV0 {
    pub(crate) fn try_from_runtime(schema: &PredictionSchema) -> Result<Self, SaveError> {
        let mut axes = save_vec(schema.axes().len(), "schema axes")?;
        for axis in schema.axes() {
            let mut categories = save_vec(axis.categories.len(), "schema categories")?;
            categories.extend(axis.categories.iter().cloned().map(WireString::from));
            axes.push(AxisV0 {
                name: WireString::from(axis.name.clone()),
                role: axis.role.into(),
                dtype: axis.dtype.into(),
                categories: categories.into(),
            });
        }
        Ok(Self { axes: axes.into() })
    }

    pub(crate) fn into_runtime_with_budget(
        self,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PredictionSchema, LoadError> {
        let mut axes = load_vec::<AxisSpec>(self.axes.len(), options, budget, "schema.axes")?;
        for (index, axis) in self.axes.into_inner().into_iter().enumerate() {
            let mut categories = load_vec::<String>(
                axis.categories.len(),
                options,
                budget,
                "schema.axis.categories",
            )?;
            categories.extend(
                axis.categories
                    .into_inner()
                    .into_iter()
                    .map(WireString::into_inner),
            );
            budget.charge_items::<String>(categories.len())?;
            axes.push(AxisSpec {
                name: axis.name.into_inner(),
                role: axis.role.into(),
                dtype: axis
                    .dtype
                    .into_runtime(&format!("schema.axes[{index}].dtype"))?,
                categories: categories.into_boxed_slice(),
            });
        }
        budget.charge_items::<AxisSpec>(axes.len())?;
        budget.charge_bytes(PredictionSchema::validation_scratch_bytes_for_axes(&axes))?;
        PredictionSchema::try_from_axes(axes, options)
    }

    #[cfg(test)]
    pub(crate) fn into_runtime(self, options: &LoadOptions) -> Result<PredictionSchema, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(options, &mut budget)
    }
}

impl TryFrom<&PredictionSchema> for PredictionSchemaV0 {
    type Error = SaveError;

    fn try_from(value: &PredictionSchema) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum CompactRuleV0 {
    Continuous {
        low: f64,
        high: f64,
        lower_closed: bool,
        upper_closed: bool,
        domain_low: f64,
        domain_high: f64,
        accept_none: bool,
    },
    Categorical {
        accepted: WireVec<u32>,
        domain: WireVec<u32>,
        accept_none: bool,
    },
    Integer {
        low: i64,
        high: i64,
        domain_low: i64,
        domain_high: i64,
        accept_none: bool,
    },
    QuantizedContinuous {
        low_index: i64,
        high_index: i64,
        lower_closed: bool,
        upper_closed: bool,
        resolution: f64,
        domain_low_index: i64,
        domain_high_index: i64,
        accept_none: bool,
    },
    Extension(ExtensionComponentV0),
}

impl CompactRuleV0 {
    pub(crate) fn try_from_runtime(rule: &CompactRule) -> Result<Self, SaveError> {
        match rule {
            CompactRule::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(Self::Continuous {
                low: *low,
                high: *high,
                lower_closed: *lower_closed,
                upper_closed: *upper_closed,
                domain_low: *domain_low,
                domain_high: *domain_high,
                accept_none: *accept_none,
            }),
            CompactRule::Categorical {
                accepted,
                domain,
                accept_none,
            } => Ok(Self::Categorical {
                accepted: accepted.to_vec().into(),
                domain: domain.to_vec().into(),
                accept_none: *accept_none,
            }),
            CompactRule::Integer {
                low,
                high,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(Self::Integer {
                low: *low,
                high: *high,
                domain_low: *domain_low,
                domain_high: *domain_high,
                accept_none: *accept_none,
            }),
            CompactRule::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none,
            } => Ok(Self::QuantizedContinuous {
                low_index: *low_index,
                high_index: *high_index,
                lower_closed: *lower_closed,
                upper_closed: *upper_closed,
                resolution: *resolution,
                domain_low_index: *domain_low_index,
                domain_high_index: *domain_high_index,
                accept_none: *accept_none,
            }),
            CompactRule::Extension(extension) => Err(SaveError::not_representable(format!(
                "runtime rule extension {} ({}, version {}) has no V0 executable factory",
                extension.key().namespace(),
                extension.key().kind(),
                extension.key().version()
            ))),
        }
    }

    pub(crate) fn into_runtime(self, budget: &mut LoadBudget) -> Result<CompactRule, LoadError> {
        match self {
            Self::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(CompactRule::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                domain_low,
                domain_high,
                accept_none,
            }),
            Self::Categorical {
                accepted,
                domain,
                accept_none,
            } => {
                budget.charge_items::<u32>(accepted.len())?;
                budget.charge_items::<u32>(domain.len())?;
                Ok(CompactRule::Categorical {
                    accepted: accepted.into_inner().into_boxed_slice(),
                    domain: domain.into_inner().into_boxed_slice(),
                    accept_none,
                })
            }
            Self::Integer {
                low,
                high,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(CompactRule::Integer {
                low,
                high,
                domain_low,
                domain_high,
                accept_none,
            }),
            Self::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none,
            } => Ok(CompactRule::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none,
            }),
            Self::Extension(component) => {
                let (key, _) = component
                    .into_key_and_payload()
                    .map_err(|reason| invalid_artifact("rule.extension", reason))?;
                if key.kind() != super::super::ExtensionKind::Rule {
                    return Err(invalid_artifact(
                        "rule.extension.kind",
                        format!("expected rule extension kind, found {}", key.kind()),
                    ));
                }
                Err(LoadError::MissingExtension {
                    namespace: key.namespace().to_string(),
                    kind: key.kind(),
                    version: key.version(),
                })
            }
        }
    }
}

impl TryFrom<&CompactRule> for CompactRuleV0 {
    type Error = SaveError;

    fn try_from(value: &CompactRule) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AxisRuleV0 {
    axis: u32,
    rule: CompactRuleV0,
}

fn rules_from_runtime(rules: &[(u32, CompactRule)]) -> Result<WireVec<AxisRuleV0>, SaveError> {
    let mut output = save_vec(rules.len(), "axis rules")?;
    for (axis, rule) in rules {
        output.push(AxisRuleV0 {
            axis: *axis,
            rule: CompactRuleV0::try_from_runtime(rule)?,
        });
    }
    Ok(output.into())
}

fn rules_into_runtime(
    rules: WireVec<AxisRuleV0>,
    options: &LoadOptions,
    budget: &mut LoadBudget,
    path: &str,
) -> Result<Vec<(u32, CompactRule)>, LoadError> {
    let mut output = load_vec(rules.len(), options, budget, path)?;
    for rule in rules.into_inner() {
        output.push((rule.axis, rule.rule.into_runtime(budget)?));
    }
    Ok(output)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum CompactNodeV0 {
    Split {
        axis: u32,
        rule: CompactRuleV0,
        left: u32,
        right: u32,
    },
    Leaf {
        payload: u32,
    },
}

impl CompactNodeV0 {
    fn try_from_runtime(node: &CompactNode) -> Result<Self, SaveError> {
        match node {
            CompactNode::Split {
                axis,
                rule,
                left,
                right,
            } => Ok(Self::Split {
                axis: *axis,
                rule: CompactRuleV0::try_from_runtime(rule)?,
                left: *left,
                right: *right,
            }),
            CompactNode::Leaf { payload } => Ok(Self::Leaf { payload: *payload }),
        }
    }

    fn into_runtime(self, budget: &mut LoadBudget) -> Result<CompactNode, LoadError> {
        match self {
            Self::Split {
                axis,
                rule,
                left,
                right,
            } => Ok(CompactNode::Split {
                axis,
                rule: rule.into_runtime(budget)?,
                left,
                right,
            }),
            Self::Leaf { payload } => Ok(CompactNode::Leaf { payload }),
        }
    }
}

impl TryFrom<&CompactNode> for CompactNodeV0 {
    type Error = SaveError;

    fn try_from(value: &CompactNode) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct OutcomeRegionV0 {
    rules: WireVec<AxisRuleV0>,
}

impl OutcomeRegionV0 {
    fn try_from_runtime(region: &OutcomeRegion) -> Result<Self, SaveError> {
        Ok(Self {
            rules: rules_from_runtime(region.rules())?,
        })
    }

    fn into_runtime(
        self,
        schema: &PredictionSchema,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<OutcomeRegion, LoadError> {
        let rules = rules_into_runtime(self.rules, options, budget, "outcome_region.rules")?;
        budget.charge_items::<(u32, CompactRule)>(rules.len())?;
        OutcomeRegion::try_from_parts(rules, schema)
    }
}

impl TryFrom<&OutcomeRegion> for OutcomeRegionV0 {
    type Error = SaveError;

    fn try_from(value: &OutcomeRegion) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PartitionLeafV0 {
    outcome: OutcomeRegionV0,
    w_xy: f64,
    w_x: f64,
    w_y: f64,
}

impl PartitionLeafV0 {
    fn try_from_runtime(leaf: &PartitionLeaf) -> Result<Self, SaveError> {
        Ok(Self {
            outcome: OutcomeRegionV0::try_from_runtime(&leaf.outcome)?,
            w_xy: leaf.w_xy,
            w_x: leaf.w_x,
            w_y: leaf.w_y,
        })
    }

    fn into_runtime(
        self,
        schema: &PredictionSchema,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionLeaf, LoadError> {
        PartitionLeaf::try_new(
            self.outcome.into_runtime(schema, options, budget)?,
            self.w_xy,
            self.w_x,
            self.w_y,
        )
    }
}

impl TryFrom<&PartitionLeaf> for PartitionLeafV0 {
    type Error = SaveError;

    fn try_from(value: &PartitionLeaf) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CompactPartitionTreeV0 {
    nodes: WireVec<CompactNodeV0>,
    leaf_payloads: WireVec<PartitionLeafV0>,
}

impl CompactPartitionTreeV0 {
    fn preflight(&self, options: &LoadOptions, prefix: &str) -> Result<u64, LoadError> {
        let node_count = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        if node_count > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: node_count,
            });
        }
        let leaf_count = u64::try_from(self.leaf_payloads.len()).unwrap_or(u64::MAX);
        if leaf_count > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: leaf_count,
            });
        }
        if self.leaf_payloads.len() > self.nodes.len() {
            let path = if prefix.is_empty() {
                "tree.leaf_payloads".to_string()
            } else {
                format!("{prefix}.tree.leaf_payloads")
            };
            return Err(invalid_artifact(
                path,
                format!(
                    "payload count {} exceeds node count {}",
                    self.leaf_payloads.len(),
                    self.nodes.len()
                ),
            ));
        }
        Ok(node_count)
    }

    fn split_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|node| matches!(node, CompactNodeV0::Split { .. }))
            .count()
    }

    fn try_from_runtime(tree: &CompactTree<PartitionLeaf>) -> Result<Self, SaveError> {
        let mut nodes = save_vec(tree.nodes().len(), "compact nodes")?;
        for node in tree.nodes() {
            nodes.push(CompactNodeV0::try_from_runtime(node)?);
        }
        let mut leaves = save_vec(tree.leaf_payloads().len(), "partition leaves")?;
        for leaf in tree.leaf_payloads() {
            leaves.push(PartitionLeafV0::try_from_runtime(leaf)?);
        }
        Ok(Self {
            nodes: nodes.into(),
            leaf_payloads: leaves.into(),
        })
    }

    fn into_runtime(
        self,
        schema: &PredictionSchema,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<CompactTree<PartitionLeaf>, LoadError> {
        self.preflight(options, "")?;
        let mut nodes = load_vec(self.nodes.len(), options, budget, "tree.nodes")?;
        for node in self.nodes.into_inner() {
            nodes.push(node.into_runtime(budget)?);
        }
        let mut leaves = load_vec(
            self.leaf_payloads.len(),
            options,
            budget,
            "tree.leaf_payloads",
        )?;
        for leaf in self.leaf_payloads.into_inner() {
            leaves.push(leaf.into_runtime(schema, options, budget)?);
        }
        budget.charge_items::<CompactNode>(nodes.len())?;
        budget.charge_items::<PartitionLeaf>(leaves.len())?;
        budget.charge_bytes(
            CompactTree::<PartitionLeaf>::validation_scratch_bytes_for_parts(
                schema,
                nodes.len(),
                leaves.len(),
            )?,
        )?;
        CompactTree::try_from_parts(nodes, leaves, schema, options)
    }
}

impl TryFrom<&CompactTree<PartitionLeaf>> for CompactPartitionTreeV0 {
    type Error = SaveError;

    fn try_from(value: &CompactTree<PartitionLeaf>) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PredictorBodyV0 {
    root_rules: WireVec<AxisRuleV0>,
    tree: CompactPartitionTreeV0,
}

impl PredictorBodyV0 {
    pub(crate) fn preflight(&self, options: &LoadOptions, prefix: &str) -> Result<u64, LoadError> {
        self.tree.preflight(options, prefix)
    }

    fn try_from_runtime(predictor: &PartitionTreePredictor) -> Result<Self, SaveError> {
        Ok(Self {
            root_rules: rules_from_runtime(predictor.root_rules())?,
            tree: CompactPartitionTreeV0::try_from_runtime(predictor.tree())?,
        })
    }

    fn into_runtime_with_budget(
        self,
        schema: Arc<PredictionSchema>,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionTreePredictor, LoadError> {
        self.preflight(options, "")?;
        let root_rules = rules_into_runtime(
            self.root_rules,
            options,
            budget,
            "partition_predictor.root_rules",
        )?;
        let tree = self.tree.into_runtime(schema.as_ref(), options, budget)?;
        budget.charge_items::<(u32, CompactRule)>(root_rules.len())?;
        budget.charge_bytes(PartitionTreePredictor::validation_scratch_bytes_for_parts(
            schema.as_ref(),
            &root_rules,
            &tree,
        )?)?;
        PartitionTreePredictor::try_from_shared_parts(schema, root_rules, tree, options)
    }

    #[cfg(test)]
    fn into_runtime(
        self,
        schema: Arc<PredictionSchema>,
        options: &LoadOptions,
    ) -> Result<PartitionTreePredictor, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(schema, options, &mut budget)
    }
}

impl TryFrom<&PartitionTreePredictor> for PredictorBodyV0 {
    type Error = SaveError;

    fn try_from(value: &PartitionTreePredictor) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FeatureImportanceV0 {
    axis: u32,
    gain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DiagnosticsV0 {
    feature_importances: WireVec<FeatureImportanceV0>,
}

impl DiagnosticsV0 {
    fn try_from_runtime(diagnostics: &PartitionTreeDiagnostics) -> Result<Self, SaveError> {
        let raw = diagnostics.feature_importances.raw();
        let mut feature_importances = save_vec(raw.len(), "feature importances")?;
        feature_importances.extend(raw.iter().map(|(axis, gain)| FeatureImportanceV0 {
            axis: *axis,
            gain: *gain,
        }));
        Ok(Self {
            feature_importances: feature_importances.into(),
        })
    }

    fn into_runtime_with_budget(
        self,
        schema: &PredictionSchema,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionTreeDiagnostics, LoadError> {
        let mut raw = load_vec(
            self.feature_importances.len(),
            options,
            budget,
            "diagnostics.feature_importances",
        )?;
        raw.extend(
            self.feature_importances
                .into_inner()
                .into_iter()
                .map(|value| (value.axis, value.gain)),
        );
        budget.charge_items::<(u32, f64)>(raw.len())?;
        let importances = FeatureImportances::try_from_raw(raw, schema)?;
        PartitionTreeDiagnostics::try_from_parts(importances, schema)
    }

    #[cfg(test)]
    fn into_runtime(
        self,
        schema: &PredictionSchema,
        options: &LoadOptions,
    ) -> Result<PartitionTreeDiagnostics, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(schema, options, &mut budget)
    }
}

impl TryFrom<&PartitionTreeDiagnostics> for DiagnosticsV0 {
    type Error = SaveError;

    fn try_from(value: &PartitionTreeDiagnostics) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum SplitKindV0 {
    Feature,
    Target,
}

impl From<SplitKind> for SplitKindV0 {
    fn from(value: SplitKind) -> Self {
        match value {
            SplitKind::XSplit => Self::Feature,
            SplitKind::YSplit => Self::Target,
        }
    }
}

impl From<SplitKindV0> for SplitKind {
    fn from(value: SplitKindV0) -> Self {
        match value {
            SplitKindV0::Feature => Self::XSplit,
            SplitKindV0::Target => Self::YSplit,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ResearchNodeV0 {
    node_id: u32,
    depth: u32,
    parent: Option<u32>,
    split_axis: Option<u32>,
    w_xy: f64,
    w_x: f64,
    w_y: f64,
    gain: Option<f64>,
    path_constraints: WireVec<AxisRuleV0>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SplitRecordV0 {
    parent: u32,
    column: WireString,
    kind: SplitKindV0,
    gain: f64,
    left: u32,
    right: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ResearchDiagnosticsV0 {
    nodes: WireVec<ResearchNodeV0>,
    split_history: WireVec<SplitRecordV0>,
}

impl ResearchDiagnosticsV0 {
    fn preflight_counts(
        &self,
        expected_nodes: usize,
        expected_splits: usize,
        options: &LoadOptions,
        prefix: &str,
    ) -> Result<(), LoadError> {
        let nodes_path = if prefix.is_empty() {
            "research.nodes".to_string()
        } else {
            format!("{prefix}.research.nodes")
        };
        let history_path = if prefix.is_empty() {
            "research.split_history".to_string()
        } else {
            format!("{prefix}.research.split_history")
        };
        let actual_nodes = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        if actual_nodes > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: actual_nodes,
            });
        }
        if self.nodes.len() != expected_nodes {
            return Err(invalid_artifact(
                nodes_path,
                format!(
                    "research node count {} does not match predictor node count {expected_nodes}",
                    self.nodes.len()
                ),
            ));
        }
        let actual_history = u64::try_from(self.split_history.len()).unwrap_or(u64::MAX);
        if actual_history > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: actual_history,
            });
        }
        if self.split_history.len() != expected_splits {
            return Err(invalid_artifact(
                history_path,
                format!(
                    "split history count {} does not match predictor split count {expected_splits}",
                    self.split_history.len()
                ),
            ));
        }
        Ok(())
    }

    fn try_from_runtime(research: &PartitionResearchDiagnostics) -> Result<Self, SaveError> {
        let mut nodes = save_vec(research.nodes().len(), "research nodes")?;
        for node in research.nodes() {
            nodes.push(ResearchNodeV0 {
                node_id: node.node_id,
                depth: node.depth,
                parent: node.parent,
                split_axis: node.split_axis,
                w_xy: node.w_xy,
                w_x: node.w_x,
                w_y: node.w_y,
                gain: node.gain,
                path_constraints: rules_from_runtime(node.path_constraints())?,
            });
        }
        let mut split_history = save_vec(research.split_history().len(), "split history")?;
        for record in research.split_history() {
            split_history.push(SplitRecordV0 {
                parent: u32::try_from(record.parent_index).map_err(|_| {
                    SaveError::not_representable("split parent index exceeds u32::MAX")
                })?,
                column: WireString::from(record.col_name.clone()),
                kind: record.split_kind.into(),
                gain: record.gain,
                left: u32::try_from(record.left_child_index).map_err(|_| {
                    SaveError::not_representable("split left child index exceeds u32::MAX")
                })?,
                right: u32::try_from(record.right_child_index).map_err(|_| {
                    SaveError::not_representable("split right child index exceeds u32::MAX")
                })?,
            });
        }
        Ok(Self {
            nodes: nodes.into(),
            split_history: split_history.into(),
        })
    }

    fn into_runtime_with_budget(
        self,
        predictor: &PartitionTreePredictor,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionResearchDiagnostics, LoadError> {
        let expected_splits = predictor
            .tree()
            .nodes()
            .iter()
            .filter(|node| matches!(node, CompactNode::Split { .. }))
            .count();
        self.preflight_counts(predictor.tree().nodes().len(), expected_splits, options, "")?;
        let mut nodes = load_vec(self.nodes.len(), options, budget, "research.nodes")?;
        for node in self.nodes.into_inner() {
            let path = rules_into_runtime(
                node.path_constraints,
                options,
                budget,
                "research.node.path_constraints",
            )?;
            budget.charge_items::<(u32, CompactRule)>(path.len())?;
            nodes.push(ResearchNode::try_new(
                node.node_id,
                node.depth,
                node.parent,
                node.split_axis,
                node.w_xy,
                node.w_x,
                node.w_y,
                node.gain,
                path,
                predictor.schema(),
            )?);
        }
        let mut split_history = load_vec(
            self.split_history.len(),
            options,
            budget,
            "research.split_history",
        )?;
        for record in self.split_history.into_inner() {
            split_history.push(SplitRecord {
                parent_index: usize::try_from(record.parent).map_err(|_| {
                    invalid_artifact("research.split.parent", "parent cannot be indexed")
                })?,
                col_name: record.column.into_inner(),
                split_kind: record.kind.into(),
                gain: record.gain,
                left_child_index: usize::try_from(record.left).map_err(|_| {
                    invalid_artifact("research.split.left", "left child cannot be indexed")
                })?,
                right_child_index: usize::try_from(record.right).map_err(|_| {
                    invalid_artifact("research.split.right", "right child cannot be indexed")
                })?,
            });
        }
        budget.charge_bytes(PartitionResearchDiagnostics::validation_scratch_bytes(
            predictor,
        )?)?;
        PartitionResearchDiagnostics::try_from_parts(nodes, split_history, predictor, options)
    }

    #[cfg(test)]
    fn into_runtime(
        self,
        predictor: &PartitionTreePredictor,
        options: &LoadOptions,
    ) -> Result<PartitionResearchDiagnostics, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(predictor, options, &mut budget)
    }
}

impl TryFrom<&PartitionResearchDiagnostics> for ResearchDiagnosticsV0 {
    type Error = SaveError;

    fn try_from(value: &PartitionResearchDiagnostics) -> Result<Self, Self::Error> {
        Self::try_from_runtime(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PartitionTreeStateV0 {
    schema: PredictionSchemaV0,
    predictor: PredictorBodyV0,
    diagnostics: DiagnosticsV0,
    research: Option<ResearchDiagnosticsV0>,
}

impl PartitionTreeStateV0 {
    pub(crate) fn preflight(
        &self,
        include_research: bool,
        options: &LoadOptions,
    ) -> Result<(), LoadError> {
        validate_research_presence(include_research, self.research.is_some(), "tree.fitted")?;
        self.predictor.preflight(options, "")?;
        if let Some(research) = &self.research {
            research.preflight_counts(
                self.predictor.tree.nodes.len(),
                self.predictor.tree.split_count(),
                options,
                "",
            )?;
        }
        Ok(())
    }

    pub(crate) fn try_from_runtime(
        state: &PartitionTreeFittedState,
        include_research: bool,
    ) -> Result<Self, SaveError> {
        let research = if include_research {
            Some(ResearchDiagnosticsV0::try_from_runtime(
                state.research_diagnostics().map_err(|_| {
                    SaveError::not_representable(
                        "research profile requested but fitted research diagnostics are unavailable",
                    )
                })?,
            )?)
        } else {
            None
        };
        Ok(Self {
            schema: PredictionSchemaV0::try_from_runtime(state.predictor().schema())?,
            predictor: PredictorBodyV0::try_from_runtime(state.predictor())?,
            diagnostics: DiagnosticsV0::try_from_runtime(state.diagnostics())?,
            research,
        })
    }

    pub(crate) fn into_runtime_with_budget(
        self,
        include_research: bool,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionTreeFittedState, LoadError> {
        self.preflight(include_research, options)?;
        let schema_value = self.schema.into_runtime_with_budget(options, budget)?;
        budget.charge_arc::<PredictionSchema>()?;
        let schema = Arc::new(schema_value);
        let predictor = self
            .predictor
            .into_runtime_with_budget(schema, options, budget)?;
        let diagnostics =
            self.diagnostics
                .into_runtime_with_budget(predictor.schema(), options, budget)?;
        let research = self
            .research
            .map(|value| value.into_runtime_with_budget(&predictor, options, budget))
            .transpose()?;
        if let Some(research) = &research {
            validate_feature_importances_against_research(
                &diagnostics,
                research,
                predictor.schema(),
                budget,
            )?;
        }
        budget.charge_bytes(
            PartitionTreeFittedState::validation_scratch_bytes_for_parts(
                &predictor,
                research.is_some(),
            )?,
        )?;
        PartitionTreeFittedState::try_from_parts(predictor, diagnostics, research, options)
    }

    #[cfg(test)]
    pub(crate) fn into_runtime(
        self,
        include_research: bool,
        options: &LoadOptions,
    ) -> Result<PartitionTreeFittedState, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(include_research, options, &mut budget)
    }

    #[cfg(test)]
    pub(crate) fn clear_research_for_test(&mut self) {
        self.research = None;
    }
}

fn validate_feature_importances_against_research(
    diagnostics: &PartitionTreeDiagnostics,
    research: &PartitionResearchDiagnostics,
    schema: &PredictionSchema,
    budget: &mut LoadBudget,
) -> Result<(), LoadError> {
    budget.charge_items::<f64>(schema.axes().len())?;
    let mut gains = Vec::new();
    gains.try_reserve_exact(schema.axes().len()).map_err(|_| {
        invalid_artifact(
            "diagnostics.feature_importances",
            "unable to allocate research consistency gains",
        )
    })?;
    gains.resize(schema.axes().len(), 0.0_f64);
    for (index, record) in research.split_history().iter().enumerate() {
        if !record.gain.is_finite() {
            return Err(invalid_artifact(
                format!("research.split_history[{index}].gain"),
                "gain must be finite",
            ));
        }
        if record.gain <= 0.0 {
            continue;
        }
        let axis = schema.axis_id(&record.col_name).ok_or_else(|| {
            invalid_artifact(
                format!("research.split_history[{index}].column"),
                "split axis is outside prediction schema",
            )
        })?;
        let axis_index = usize::try_from(axis).map_err(|_| {
            invalid_artifact(
                format!("research.split_history[{index}].column"),
                "split axis cannot be indexed",
            )
        })?;
        gains[axis_index] += record.gain;
        if !gains[axis_index].is_finite() {
            return Err(invalid_artifact(
                "diagnostics.feature_importances",
                "cumulative research gain is not finite",
            ));
        }
    }

    let actual = diagnostics.feature_importances.raw();
    let mut actual_index = 0;
    for (axis_index, expected_gain) in gains.into_iter().enumerate() {
        if expected_gain <= 0.0 {
            continue;
        }
        let expected_axis = u32::try_from(axis_index).map_err(|_| {
            invalid_artifact(
                "diagnostics.feature_importances",
                "schema axis cannot be represented by u32",
            )
        })?;
        let Some((actual_axis, actual_gain)) = actual.get(actual_index) else {
            return Err(invalid_artifact(
                "diagnostics.feature_importances",
                "positive research gain is missing from essential diagnostics",
            ));
        };
        if *actual_axis != expected_axis || actual_gain.to_bits() != expected_gain.to_bits() {
            return Err(invalid_artifact(
                "diagnostics.feature_importances",
                "essential diagnostics do not exactly match retained research split history",
            ));
        }
        actual_index += 1;
    }
    if actual_index != actual.len() {
        return Err(invalid_artifact(
            "diagnostics.feature_importances",
            "essential diagnostics contain gains absent from retained research split history",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PartitionTreeMemberV0 {
    predictor: PredictorBodyV0,
    diagnostics: DiagnosticsV0,
    research: Option<ResearchDiagnosticsV0>,
}

impl PartitionTreeMemberV0 {
    pub(crate) fn try_from_runtime(
        state: &PartitionTreeFittedState,
        include_research: bool,
    ) -> Result<Self, SaveError> {
        let research = if include_research {
            Some(ResearchDiagnosticsV0::try_from_runtime(
                state.research_diagnostics().map_err(|_| {
                    SaveError::not_representable(
                        "research profile requested but forest member research diagnostics are unavailable",
                    )
                })?,
            )?)
        } else {
            None
        };
        Ok(Self {
            predictor: PredictorBodyV0::try_from_runtime(state.predictor())?,
            diagnostics: DiagnosticsV0::try_from_runtime(state.diagnostics())?,
            research,
        })
    }

    pub(crate) fn into_runtime(
        self,
        schema: Arc<PredictionSchema>,
        include_research: bool,
        options: &LoadOptions,
        budget: &mut LoadBudget,
        index: usize,
    ) -> Result<PartitionTreeFittedState, LoadError> {
        validate_research_presence(
            include_research,
            self.research.is_some(),
            &format!("forest.members[{index}]"),
        )?;
        let predictor = self
            .predictor
            .into_runtime_with_budget(schema, options, budget)?;
        let diagnostics =
            self.diagnostics
                .into_runtime_with_budget(predictor.schema(), options, budget)?;
        let research = self
            .research
            .map(|value| value.into_runtime_with_budget(&predictor, options, budget))
            .transpose()?;
        if let Some(research) = &research {
            validate_feature_importances_against_research(
                &diagnostics,
                research,
                predictor.schema(),
                budget,
            )?;
        }
        budget.charge_bytes(
            PartitionTreeFittedState::validation_scratch_bytes_for_parts(
                &predictor,
                research.is_some(),
            )?,
        )?;
        PartitionTreeFittedState::try_from_parts(predictor, diagnostics, research, options)
    }

    pub(crate) fn node_count(&self) -> usize {
        self.predictor.tree.nodes.len()
    }

    pub(crate) fn preflight(
        &self,
        include_research: bool,
        options: &LoadOptions,
        path: &str,
    ) -> Result<u64, LoadError> {
        validate_research_presence(include_research, self.research.is_some(), path)?;
        self.predictor.preflight(options, path)?;
        if let Some(research) = &self.research {
            research.preflight_counts(
                self.predictor.tree.nodes.len(),
                self.predictor.tree.split_count(),
                options,
                path,
            )?;
        }
        Ok(u64::try_from(self.node_count()).unwrap_or(u64::MAX))
    }

    #[cfg(test)]
    pub(crate) fn clear_research_for_test(&mut self) {
        self.research = None;
    }

    #[cfg(test)]
    pub(crate) fn append_poison_leaf_for_test(&mut self) {
        let mut poison = self.predictor.tree.leaf_payloads[0].clone();
        poison.w_xy = f64::NAN;
        while self.predictor.tree.leaf_payloads.len() <= self.predictor.tree.nodes.len() {
            self.predictor.tree.leaf_payloads.0.push(poison.clone());
        }
    }

    #[cfg(test)]
    pub(crate) fn perturb_feature_importance_for_test(&mut self) {
        let importance = self
            .diagnostics
            .feature_importances
            .first_mut()
            .expect("fitted fixture must have positive feature importance");
        importance.gain = f64::from_bits(importance.gain.to_bits() + 1);
    }
}

pub(crate) fn validate_research_presence(
    research_profile: bool,
    research_present: bool,
    path: &str,
) -> Result<(), LoadError> {
    if research_profile != research_present {
        return Err(invalid_artifact(
            format!("{path}.research"),
            if research_profile {
                "research-profile fitted state must contain research diagnostics"
            } else {
                "production-profile fitted state must omit research diagnostics"
            },
        ));
    }
    Ok(())
}

fn save_vec<T>(len: usize, what: &str) -> Result<Vec<T>, SaveError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        SaveError::not_representable(format!("unable to allocate {what} for artifact conversion"))
    })?;
    Ok(values)
}

fn load_vec<T>(
    len: usize,
    options: &LoadOptions,
    budget: &mut LoadBudget,
    path: &str,
) -> Result<Vec<T>, LoadError> {
    let items = u64::try_from(len).unwrap_or(u64::MAX);
    if items > options.max_collection_items {
        return Err(LoadError::SizeLimitExceeded {
            limit: options.max_collection_items,
            actual: items,
        });
    }
    budget.charge_items::<T>(len)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| invalid_artifact(path, format!("unable to allocate {len} runtime values")))?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::Arc,
    };

    use arrow_array::record_batch;
    use estimators::PTFrame;
    use estimators::api::Estimator;

    use crate::{
        PartitionTree,
        artifact::{
            ExtensionKey, ExtensionKind,
            codec::{decode_value_v0, encode_value_v0},
            extension::ExtensionComponentV0,
        },
    };

    use super::*;

    fn fitted_state() -> PartitionTreeFittedState {
        let x =
            PTFrame::from_batch(record_batch!(("x", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
                .unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("y", Float64, [0.0_f64, 0.0, 1.0, 1.0])).unwrap())
                .unwrap();
        let mut model = PartitionTree::with_defaults();
        model.params_mut().max_leaves = 3;
        model.params_mut().boundaries_expansion_factor = 0.0;
        model
            .fit(&x, &y, None)
            .unwrap()
            .fitted_state()
            .unwrap()
            .clone()
    }

    fn wire_round_trip<T>(value: &T) -> T
    where
        T: Serialize + serde::de::DeserializeOwned,
    {
        decode_value_v0(&encode_value_v0(value).unwrap(), &LoadOptions::default()).unwrap()
    }

    fn decoded_predictor() -> (Arc<PredictionSchema>, PredictorBodyV0) {
        let state = fitted_state();
        let schema = PredictionSchemaV0::try_from_runtime(state.predictor().schema()).unwrap();
        let body = PredictorBodyV0::try_from_runtime(state.predictor()).unwrap();
        (
            Arc::new(schema.into_runtime(&LoadOptions::default()).unwrap()),
            wire_round_trip(&body),
        )
    }

    fn assert_body_rejected(body: PredictorBodyV0, schema: Arc<PredictionSchema>) {
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let decoded = wire_round_trip(&body);
            decoded.into_runtime(schema, &LoadOptions::default())
        }));
        assert!(matches!(outcome, Ok(Err(_))));
    }

    #[test]
    fn hostile_topology_ids_cycles_unreachable_nodes_and_payloads_are_typed_errors() {
        let (schema, body) = decoded_predictor();
        assert!(
            body.clone()
                .into_runtime(Arc::clone(&schema), &LoadOptions::default())
                .is_ok()
        );

        let mut out_of_range = body.clone();
        let CompactNodeV0::Split { left, .. } = &mut out_of_range.tree.nodes[0] else {
            panic!("fixture root must split")
        };
        *left = u32::MAX;
        assert_body_rejected(out_of_range, Arc::clone(&schema));

        let mut cycle = body.clone();
        let CompactNodeV0::Split { left, .. } = &mut cycle.tree.nodes[0] else {
            panic!("fixture root must split")
        };
        *left = 0;
        assert_body_rejected(cycle, Arc::clone(&schema));

        let mut unreachable = body.clone();
        let CompactNodeV0::Split { left, right, .. } = &mut unreachable.tree.nodes[0] else {
            panic!("fixture root must split")
        };
        *left = *right;
        assert_body_rejected(unreachable, Arc::clone(&schema));

        let mut payload_body = body;
        let leaf = payload_body
            .tree
            .nodes
            .iter_mut()
            .find(|node| matches!(node, CompactNodeV0::Leaf { .. }))
            .unwrap();
        let CompactNodeV0::Leaf { payload } = leaf else {
            unreachable!()
        };
        *payload = u32::MAX;
        assert_body_rejected(payload_body, schema);
    }

    fn categorical_schema() -> PredictionSchemaV0 {
        PredictionSchemaV0 {
            axes: vec![AxisV0 {
                name: WireString::from("target_category"),
                role: AxisRoleV0::Target,
                dtype: LogicalDTypeV0::Categorical,
                categories: vec![
                    WireString::from("a"),
                    WireString::from("b"),
                    WireString::from("c"),
                ]
                .into(),
            }]
            .into(),
        }
    }

    fn categorical_body() -> PredictorBodyV0 {
        let root_rule = CompactRuleV0::Categorical {
            accepted: vec![0, 2].into(),
            domain: vec![0, 2].into(),
            accept_none: true,
        };
        PredictorBodyV0 {
            root_rules: vec![AxisRuleV0 {
                axis: 0,
                rule: root_rule.clone(),
            }]
            .into(),
            tree: CompactPartitionTreeV0 {
                nodes: vec![CompactNodeV0::Leaf { payload: 0 }].into(),
                leaf_payloads: vec![PartitionLeafV0 {
                    outcome: OutcomeRegionV0 {
                        rules: vec![AxisRuleV0 {
                            axis: 0,
                            rule: root_rule,
                        }]
                        .into(),
                    },
                    w_xy: 1.0,
                    w_x: 1.0,
                    w_y: 1.0,
                }]
                .into(),
            },
        }
    }

    #[test]
    fn gapped_categorical_domains_load_but_unsorted_duplicate_and_out_of_range_ids_do_not() {
        let schema = Arc::new(
            wire_round_trip(&categorical_schema())
                .into_runtime(&LoadOptions::default())
                .unwrap(),
        );
        let body = categorical_body();
        assert!(
            wire_round_trip(&body)
                .into_runtime(Arc::clone(&schema), &LoadOptions::default())
                .is_ok()
        );

        for ids in [vec![2, 0], vec![0, 0], vec![0, 3]] {
            let mut hostile = body.clone();
            let CompactRuleV0::Categorical {
                accepted, domain, ..
            } = &mut hostile.root_rules[0].rule
            else {
                unreachable!()
            };
            if ids == vec![0, 0] {
                *domain = ids.into();
            } else {
                *accepted = ids.into();
            }
            assert_body_rejected(hostile, Arc::clone(&schema));
        }
    }

    #[test]
    fn nonfinite_leaf_mass_and_contradictory_outcome_are_rejected() {
        let schema = Arc::new(
            categorical_schema()
                .into_runtime(&LoadOptions::default())
                .unwrap(),
        );
        let body = categorical_body();

        let mut nonfinite = body.clone();
        nonfinite.tree.leaf_payloads[0].w_xy = f64::NAN;
        assert_body_rejected(nonfinite, Arc::clone(&schema));

        let mut contradictory = body;
        let CompactRuleV0::Categorical { accepted, .. } =
            &mut contradictory.tree.leaf_payloads[0].outcome.rules[0].rule
        else {
            unreachable!()
        };
        *accepted = vec![0].into();
        assert_body_rejected(contradictory, schema);
    }

    #[test]
    fn duplicate_schema_axes_and_nonfinite_diagnostic_gains_are_rejected() {
        let mut schema = categorical_schema();
        schema.axes.0.push(schema.axes[0].clone());
        let decoded = wire_round_trip(&schema);
        assert!(decoded.into_runtime(&LoadOptions::default()).is_err());

        let state = fitted_state();
        let mut diagnostics = DiagnosticsV0::try_from_runtime(state.diagnostics()).unwrap();
        if diagnostics.feature_importances.is_empty() {
            diagnostics.feature_importances.0.push(FeatureImportanceV0 {
                axis: 0,
                gain: f64::NAN,
            });
        } else {
            diagnostics.feature_importances[0].gain = f64::INFINITY;
        }
        let decoded = wire_round_trip(&diagnostics);
        assert!(
            decoded
                .into_runtime(state.predictor().schema(), &LoadOptions::default())
                .is_err()
        );
    }

    #[test]
    fn nonfinite_research_gain_is_rejected_after_wire_decode() {
        let state = fitted_state();
        let mut research =
            ResearchDiagnosticsV0::try_from_runtime(state.research_diagnostics().unwrap()).unwrap();
        let split = research
            .split_history
            .first_mut()
            .expect("fixture must have a split");
        split.gain = f64::NAN;
        let decoded = wire_round_trip(&research);

        assert!(
            decoded
                .into_runtime(state.predictor(), &LoadOptions::default())
                .is_err()
        );
    }

    #[test]
    fn compact_and_research_cardinalities_are_rejected_before_element_conversion() {
        let state = fitted_state();
        let schema = Arc::new(
            PredictionSchemaV0::try_from_runtime(state.predictor().schema())
                .unwrap()
                .into_runtime(&LoadOptions::default())
                .unwrap(),
        );
        let mut body = PredictorBodyV0::try_from_runtime(state.predictor()).unwrap();
        let mut poison_leaf = body.tree.leaf_payloads[0].clone();
        poison_leaf.w_xy = f64::NAN;
        body.tree.leaf_payloads.0.push(poison_leaf);
        while body.tree.leaf_payloads.len() <= body.tree.nodes.len() {
            body.tree
                .leaf_payloads
                .0
                .push(body.tree.leaf_payloads[0].clone());
        }
        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            wire_round_trip(&body).into_runtime_with_budget(schema, &options, &mut budget)
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, reason }))
                if path == "tree.leaf_payloads" && reason.contains("count")
        ));
        assert_eq!(budget.used(), 0);

        let mut research =
            ResearchDiagnosticsV0::try_from_runtime(state.research_diagnostics().unwrap()).unwrap();
        let mut poison_node = research.nodes[0].clone();
        poison_node.w_xy = f64::NAN;
        research.nodes.0.push(poison_node);
        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            wire_round_trip(&research).into_runtime_with_budget(
                state.predictor(),
                &options,
                &mut budget,
            )
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, reason }))
                if path == "research.nodes" && reason.contains("count")
        ));
        assert_eq!(budget.used(), 0);

        let mut research =
            ResearchDiagnosticsV0::try_from_runtime(state.research_diagnostics().unwrap()).unwrap();
        let mut poison_record = research.split_history[0].clone();
        poison_record.gain = f64::NAN;
        research.split_history.0.push(poison_record);
        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            wire_round_trip(&research).into_runtime_with_budget(
                state.predictor(),
                &options,
                &mut budget,
            )
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, reason }))
                if path == "research.split_history" && reason.contains("count")
        ));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn leaf_research_node_and_history_counts_obey_max_nodes_before_conversion() {
        let state = fitted_state();
        let mut body = PredictorBodyV0::try_from_runtime(state.predictor()).unwrap();
        while body.tree.leaf_payloads.len() <= body.tree.nodes.len() {
            body.tree
                .leaf_payloads
                .0
                .push(body.tree.leaf_payloads[0].clone());
        }
        let node_limit = u32::try_from(body.tree.nodes.len()).unwrap();
        let options = LoadOptions {
            max_nodes: node_limit,
            ..LoadOptions::default()
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| body.preflight(&options, "")));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
                if limit == u64::from(node_limit)
                    && actual == u64::try_from(body.tree.leaf_payloads.len()).unwrap()
        ));

        let mut research =
            ResearchDiagnosticsV0::try_from_runtime(state.research_diagnostics().unwrap()).unwrap();
        research.nodes.0.push(research.nodes[0].clone());
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            research.preflight_counts(
                state.predictor().tree().nodes().len(),
                state
                    .predictor()
                    .tree()
                    .nodes()
                    .iter()
                    .filter(|node| matches!(node, CompactNode::Split { .. }))
                    .count(),
                &options,
                "",
            )
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
                if limit == u64::from(node_limit)
                    && actual == u64::try_from(research.nodes.len()).unwrap()
        ));

        let mut research =
            ResearchDiagnosticsV0::try_from_runtime(state.research_diagnostics().unwrap()).unwrap();
        while research.split_history.len() <= usize::try_from(node_limit).unwrap() {
            research
                .split_history
                .0
                .push(research.split_history[0].clone());
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            research.preflight_counts(
                state.predictor().tree().nodes().len(),
                state
                    .predictor()
                    .tree()
                    .nodes()
                    .iter()
                    .filter(|node| matches!(node, CompactNode::Split { .. }))
                    .count(),
                &options,
                "",
            )
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
                if limit == u64::from(node_limit)
                    && actual == u64::try_from(research.split_history.len()).unwrap()
        ));
    }

    #[test]
    fn research_feature_importances_must_match_retained_history_exactly() {
        let state = fitted_state();
        let mut fitted = PartitionTreeStateV0::try_from_runtime(&state, true).unwrap();
        let importance = fitted
            .diagnostics
            .feature_importances
            .first_mut()
            .expect("fixture must have positive feature importance");
        importance.gain = f64::from_bits(importance.gain.to_bits() + 1);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            wire_round_trip(&fitted).into_runtime(true, &LoadOptions::default())
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, .. }))
                if path == "diagnostics.feature_importances"
        ));

        let mut missing = PartitionTreeStateV0::try_from_runtime(&state, true).unwrap();
        missing.diagnostics.feature_importances.0.clear();
        assert!(matches!(
            wire_round_trip(&missing).into_runtime(true, &LoadOptions::default()),
            Err(LoadError::InvalidArtifact { path, .. })
                if path == "diagnostics.feature_importances"
        ));

        let mut extra = PartitionTreeStateV0::try_from_runtime(&state, true).unwrap();
        extra
            .diagnostics
            .feature_importances
            .0
            .push(FeatureImportanceV0 {
                axis: u32::MAX,
                gain: 1.0,
            });
        assert!(matches!(
            wire_round_trip(&extra).into_runtime(true, &LoadOptions::default()),
            Err(LoadError::InvalidArtifact { path, .. })
                if path == "diagnostics.feature_importances"
                    || path.starts_with("feature_importances.raw")
        ));
    }

    #[test]
    fn opaque_rule_extension_fails_typed_before_constructing_runtime_state() {
        let schema = Arc::new(
            categorical_schema()
                .into_runtime(&LoadOptions::default())
                .unwrap(),
        );
        let mut body = categorical_body();
        let key = ExtensionKey::new("org.example.rule", ExtensionKind::Rule, 9).unwrap();
        body.root_rules[0].rule = CompactRuleV0::Extension(
            ExtensionComponentV0::from_key_and_payload(key, vec![1, 2, 3]),
        );

        let result = wire_round_trip(&body).into_runtime(schema, &LoadOptions::default());
        assert!(matches!(
            result,
            Err(LoadError::MissingExtension {
                namespace,
                kind: ExtensionKind::Rule,
                version: 9,
            }) if namespace == "org.example.rule"
        ));

        let key = ExtensionKey::new("org.example.runtime-rule", ExtensionKind::Rule, 1).unwrap();
        let runtime_rule = CompactRule::Extension(
            crate::predict::CompactRuleExtension::new(key, vec![4, 5, 6]).unwrap(),
        );
        assert!(matches!(
            CompactRuleV0::try_from_runtime(&runtime_rule),
            Err(SaveError::NotRepresentable { .. })
        ));

        let mut wrong_kind = categorical_body();
        let key = ExtensionKey::new("org.example.not-a-rule", ExtensionKind::Loss, 4).unwrap();
        wrong_kind.root_rules[0].rule =
            CompactRuleV0::Extension(ExtensionComponentV0::from_key_and_payload(key, vec![7, 8]));
        let result = wire_round_trip(&wrong_kind).into_runtime(
            Arc::new(
                categorical_schema()
                    .into_runtime(&LoadOptions::default())
                    .unwrap(),
            ),
            &LoadOptions::default(),
        );
        assert!(matches!(
            result,
            Err(LoadError::InvalidArtifact { path, .. }) if path == "rule.extension.kind"
        ));
    }
}
