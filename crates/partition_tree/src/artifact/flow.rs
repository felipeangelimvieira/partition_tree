//! The Flow artifact stores the fitted scalar base and chronological cuts in each retained member path.
use super::{
    BaseCdf, BaseCdfKind, FlowLayer, FlowMember, FlowOutcomeBase, FlowPartitionTree,
    FlowSplitGainMode, FlowTargetKind, QuantizedFlowBase, ValidationCriterion,
};
use crate::{
    Cell, LogicalDType,
    artifact::{
        ArtifactOptions, LoadError, LoadOptions, ModelKind, ModelPersistence, SaveError,
        codec::{decode_model, encode_enveloped},
        model::{
            ProvenanceV0, ScheduleV0, invalid_artifact, profile_id, read_artifact_file,
            validate_payload_profile, write_artifact_file,
        },
        tree::{
            growth_v0::{GrowthTreeV0, index},
            v0::{
                CompactRuleV0, DTypeOverrideV0, PredictionSchemaV0, XSplitBackendV0,
                dtype_overrides_from_runtime, dtype_overrides_into_runtime,
            },
        },
        wire::{LoadBudget, WireString, WireVec},
    },
    loss::SplitObjective,
    parallelism::WorkerBudget,
    predict::{AxisRole, AxisSpec, CompactRule, PredictionSchema},
    split_result::SplitKind,
};
use polars::prelude::{DataType, Schema};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::Path};

fn size(v: u64) -> Result<usize, LoadError> {
    usize::try_from(v)
        .map_err(|_| invalid_artifact("params", "integer exceeds platform index range"))
}
#[derive(Serialize, Deserialize)]
enum Criterion {
    Nll,
    Crps,
    Mae,
}
impl From<Criterion> for ValidationCriterion {
    fn from(value: Criterion) -> Self {
        match value {
            Criterion::Nll => Self::Nll,
            Criterion::Crps => Self::Crps,
            Criterion::Mae => Self::Mae,
        }
    }
}
impl From<ValidationCriterion> for Criterion {
    fn from(value: ValidationCriterion) -> Self {
        match value {
            ValidationCriterion::Nll => Self::Nll,
            ValidationCriterion::Crps => Self::Crps,
            ValidationCriterion::Mae => Self::Mae,
        }
    }
}
#[derive(Serialize, Deserialize)]
enum Gain {
    Unconstrained,
    SmoothingAware,
    LearningRateAware,
    Realized,
}
impl From<Gain> for FlowSplitGainMode {
    fn from(value: Gain) -> Self {
        match value {
            Gain::Unconstrained => Self::Unconstrained,
            Gain::SmoothingAware => Self::SmoothingAware,
            Gain::LearningRateAware => Self::LearningRateAware,
            Gain::Realized => Self::Realized,
        }
    }
}
impl From<FlowSplitGainMode> for Gain {
    fn from(value: FlowSplitGainMode) -> Self {
        match value {
            FlowSplitGainMode::Unconstrained => Self::Unconstrained,
            FlowSplitGainMode::SmoothingAware => Self::SmoothingAware,
            FlowSplitGainMode::LearningRateAware => Self::LearningRateAware,
            FlowSplitGainMode::Realized => Self::Realized,
        }
    }
}
#[derive(Serialize, Deserialize)]
enum BaseKind {
    Marginal,
    Affine,
    MarginalExpanded,
}
impl From<BaseKind> for BaseCdfKind {
    fn from(value: BaseKind) -> Self {
        match value {
            BaseKind::Marginal => Self::Marginal,
            BaseKind::Affine => Self::Affine,
            BaseKind::MarginalExpanded => Self::MarginalExpanded,
        }
    }
}
impl From<BaseCdfKind> for BaseKind {
    fn from(value: BaseCdfKind) -> Self {
        match value {
            BaseCdfKind::Marginal => Self::Marginal,
            BaseCdfKind::Affine => Self::Affine,
            BaseCdfKind::MarginalExpanded => Self::MarginalExpanded,
        }
    }
}
#[derive(Serialize, Deserialize)]
enum Objective {
    Nll,
    Mise,
    SkewKl { weight: f64 },
    JensenShannon,
    Hellinger,
}
impl From<Objective> for SplitObjective {
    fn from(value: Objective) -> Self {
        match value {
            Objective::Nll => Self::Nll,
            Objective::Mise => Self::Mise,
            Objective::SkewKl { weight } => Self::SkewKl { weight },
            Objective::JensenShannon => Self::JensenShannon,
            Objective::Hellinger => Self::Hellinger,
        }
    }
}
impl From<SplitObjective> for Objective {
    fn from(value: SplitObjective) -> Self {
        match value {
            SplitObjective::Nll => Self::Nll,
            SplitObjective::Mise => Self::Mise,
            SplitObjective::SkewKl { weight } => Self::SkewKl { weight },
            SplitObjective::JensenShannon => Self::JensenShannon,
            SplitObjective::Hellinger => Self::Hellinger,
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Params {
    n_rounds: u64,
    n_members: u64,
    n_exhaustive_members: u64,
    member_pair_budget: Option<u64>,
    learning_rate: ScheduleV0,
    leaf_smoothing_lambda: f64,
    leaf_density_floor: f64,
    objective: Objective,
    split_gain_mode: Gain,
    base_cdf_kind: BaseKind,
    base_cdf_knots: u64,
    boundaries_expansion_factor: f64,
    dtype_overrides: WireVec<DTypeOverrideV0>,
    max_depth: u64,
    max_leaves: u64,
    max_x_splits: Option<u64>,
    max_y_splits: Option<u64>,
    min_samples_xy: f64,
    min_samples_x: f64,
    min_samples_y: f64,
    min_samples_split: f64,
    min_gain: f64,
    min_volume_fraction: f64,
    max_candidate_split_points: Option<u64>,
    x_split_backend: XSplitBackendV0,
    x_max_bins: u64,
    row_subsampling_per_tree: Option<f64>,
    row_subsampling_per_tree_with_replacement: bool,
    col_subsample_per_node: Option<f64>,
    seed: Option<u64>,
    validation_fraction: Option<f64>,
    validation_criterion: Criterion,
    early_stopping_rounds: Option<u64>,
    n_jobs: Option<i64>,
}
impl Params {
    fn encode(m: &FlowPartitionTree) -> Result<Self, SaveError> {
        m.validate_params()
            .map_err(|e| SaveError::not_representable(format!("{e:?}")))?;
        Ok(Self {
            n_rounds: m.n_rounds as u64,
            n_members: m.n_members as u64,
            n_exhaustive_members: m.n_exhaustive_members as u64,
            member_pair_budget: m.member_pair_budget.map(|i| i as u64),
            learning_rate: (&m.learning_rate).into(),
            leaf_smoothing_lambda: m.leaf_smoothing_lambda,
            leaf_density_floor: m.leaf_density_floor,
            objective: m.objective.into(),
            split_gain_mode: m.split_gain_mode.into(),
            base_cdf_kind: m.base_cdf_kind.into(),
            base_cdf_knots: m.base_cdf_knots as u64,
            boundaries_expansion_factor: m.boundaries_expansion_factor,
            dtype_overrides: dtype_overrides_from_runtime(&m.dtype_overrides)?,
            max_depth: m.max_depth as u64,
            max_leaves: m.max_leaves as u64,
            max_x_splits: m.max_x_splits.map(|i| i as u64),
            max_y_splits: m.max_y_splits.map(|i| i as u64),
            min_samples_xy: m.min_samples_xy,
            min_samples_x: m.min_samples_x,
            min_samples_y: m.min_samples_y,
            min_samples_split: m.min_samples_split,
            min_gain: m.min_gain,
            min_volume_fraction: m.min_volume_fraction,
            max_candidate_split_points: m.max_candidate_split_points.map(|i| i as u64),
            x_split_backend: m.x_split_backend.into(),
            x_max_bins: m.x_max_bins as u64,
            row_subsampling_per_tree: m.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: m.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: m.col_subsample_per_node,
            seed: m.seed,
            validation_fraction: m.validation_fraction,
            validation_criterion: m.validation_criterion.into(),
            early_stopping_rounds: m.early_stopping_rounds.map(|i| i as u64),
            n_jobs: m.n_jobs.requested(),
        })
    }
    fn decode(
        self,
        o: &LoadOptions,
        budget: &mut LoadBudget,
        col_subsample_per_tree: Option<f64>,
    ) -> Result<FlowPartitionTree, LoadError> {
        let m = FlowPartitionTree {
            n_rounds: size(self.n_rounds)?,
            n_members: size(self.n_members)?,
            n_exhaustive_members: size(self.n_exhaustive_members)?,
            member_pair_budget: self.member_pair_budget.map(size).transpose()?,
            learning_rate: self.learning_rate.into(),
            leaf_smoothing_lambda: self.leaf_smoothing_lambda,
            leaf_density_floor: self.leaf_density_floor,
            objective: self.objective.into(),
            split_gain_mode: self.split_gain_mode.into(),
            base_cdf_kind: self.base_cdf_kind.into(),
            base_cdf_knots: size(self.base_cdf_knots)?,
            boundaries_expansion_factor: self.boundaries_expansion_factor,
            dtype_overrides: dtype_overrides_into_runtime(self.dtype_overrides, o, budget)?,
            max_depth: size(self.max_depth)?,
            max_leaves: size(self.max_leaves)?,
            max_x_splits: self.max_x_splits.map(size).transpose()?,
            max_y_splits: self.max_y_splits.map(size).transpose()?,
            min_samples_xy: self.min_samples_xy,
            min_samples_x: self.min_samples_x,
            min_samples_y: self.min_samples_y,
            min_samples_split: self.min_samples_split,
            min_gain: self.min_gain,
            min_volume_fraction: self.min_volume_fraction,
            max_candidate_split_points: self.max_candidate_split_points.map(size).transpose()?,
            x_split_backend: self.x_split_backend.into(),
            x_max_bins: size(self.x_max_bins)?,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            col_subsample_per_tree,
            seed: self.seed,
            validation_fraction: self.validation_fraction,
            validation_criterion: self.validation_criterion.into(),
            early_stopping_rounds: self.early_stopping_rounds.map(size).transpose()?,
            n_jobs: WorkerBudget::new(self.n_jobs)
                .map_err(|e| invalid_artifact("params.n_jobs", e))?,
            ..Default::default()
        };
        m.validate_params()
            .map_err(|e| invalid_artifact("params", format!("{e:?}")))?;
        Ok(m)
    }
}

#[derive(Serialize, Deserialize)]
enum Base {
    Marginal {
        y: WireVec<f64>,
        u: WireVec<f64>,
    },
    Affine {
        lo: f64,
        hi: f64,
    },
    // Wire discriminant 2 is reserved.
    #[allow(dead_code)]
    Reserved,
    UniformLattice {
        resolution: f64,
        domain: (i64, i64),
    },
}

impl Base {
    fn encode(base: &FlowOutcomeBase) -> Self {
        match base {
            FlowOutcomeBase::Continuous(BaseCdf::Marginal { knots_y, knots_u }) => Self::Marginal {
                y: knots_y.clone().into(),
                u: knots_u.clone().into(),
            },
            FlowOutcomeBase::Continuous(BaseCdf::Affine { lo, hi }) => {
                Self::Affine { lo: *lo, hi: *hi }
            }
            FlowOutcomeBase::Quantized(base) => Self::UniformLattice {
                resolution: base.resolution(),
                domain: base.domain_indices(),
            },
        }
    }

    fn decode(self) -> Result<FlowOutcomeBase, LoadError> {
        let invalid = |e: String| invalid_artifact("base", e);
        Ok(match self {
            Self::Marginal { y, u } => {
                if u.len() != y.len()
                    || u.len() < 2
                    || ![&y, &u].iter().all(|v| {
                        v.iter().all(|x| x.is_finite()) && v.windows(2).all(|w| w[0] < w[1])
                    })
                    || u[0] < 0.
                    || u[u.len() - 1] != 1.
                {
                    return Err(invalid_artifact(
                        "base.knots",
                        "expected aligned, increasing physical and probability coordinates",
                    ));
                }
                FlowOutcomeBase::Continuous(BaseCdf::Marginal {
                    knots_y: y.into_inner(),
                    knots_u: u.into_inner(),
                })
            }
            Self::Affine { lo, hi } if lo.is_finite() && hi.is_finite() && hi > lo => {
                FlowOutcomeBase::Continuous(BaseCdf::Affine { lo, hi })
            }
            Self::UniformLattice { resolution, domain } => FlowOutcomeBase::Quantized(
                QuantizedFlowBase::from_uniform_domain(resolution, domain).map_err(invalid)?,
            ),
            _ => {
                return Err(invalid_artifact("base", "invalid support"));
            }
        })
    }
}

// Physical input dtypes preserve the fitted Polars schema, independently of logical overrides.
#[derive(Serialize, Deserialize)]
enum Physical {
    Null,
    F32,
    F64,
    I32,
    I64,
    String,
    Categorical {
        name: WireString,
        namespace: WireString,
        bits: u8,
    },
    Enum(WireVec<WireString>),
}
impl Physical {
    fn encode(dtype: &DataType) -> Result<Self, SaveError> {
        use polars::prelude::CategoricalPhysical;
        Ok(match dtype {
            DataType::Null => Self::Null,
            DataType::Float32 => Self::F32,
            DataType::Float64 => Self::F64,
            DataType::Int32 => Self::I32,
            DataType::Int64 => Self::I64,
            DataType::String => Self::String,
            DataType::Categorical(c, _) => Self::Categorical {
                name: c.name().to_string().into(),
                namespace: c.namespace().to_string().into(),
                bits: match c.physical() {
                    CategoricalPhysical::U8 => 8,
                    CategoricalPhysical::U16 => 16,
                    CategoricalPhysical::U32 => 32,
                },
            },
            DataType::Enum(c, _) => Self::Enum(
                c.categories()
                    .values_iter()
                    .map(WireString::from)
                    .collect::<Vec<_>>()
                    .into(),
            ),
            other => {
                return Err(SaveError::not_representable(format!(
                    "unsupported Flow feature dtype {other}"
                )));
            }
        })
    }
    fn decode(self, budget: &mut LoadBudget) -> Result<DataType, LoadError> {
        use polars::prelude::{CategoricalPhysical, Categories, FrozenCategories};
        Ok(match self {
            Self::Null => DataType::Null,
            Self::F32 => DataType::Float32,
            Self::F64 => DataType::Float64,
            Self::I32 => DataType::Int32,
            Self::I64 => DataType::Int64,
            Self::String => DataType::String,
            Self::Categorical {
                name,
                namespace,
                bits,
            } => {
                budget.charge_bytes(512 + name.len() as u64 + namespace.len() as u64)?;
                let physical = match bits {
                    8 => CategoricalPhysical::U8,
                    16 => CategoricalPhysical::U16,
                    32 => CategoricalPhysical::U32,
                    _ => {
                        return Err(invalid_artifact(
                            "schema.physical",
                            "invalid categorical index width",
                        ));
                    }
                };
                DataType::from_categories(Categories::new(
                    name.into_inner().into(),
                    namespace.into_inner().into(),
                    physical,
                ))
            }
            Self::Enum(names) => {
                for name in names.iter() {
                    budget.charge_bytes(256 + 2 * name.len() as u64)?;
                }
                DataType::from_frozen_categories(
                    FrozenCategories::new(names.iter().map(|n| n.as_ref()))
                        .map_err(|e| invalid_artifact("schema.physical", e.to_string()))?,
                )
            }
        })
    }
}

#[derive(Serialize, Deserialize)]
struct RootRule {
    axis: u32,
    rule: CompactRuleV0,
}
#[derive(Serialize, Deserialize)]
struct Layer {
    root: WireVec<u32>,
    tree: GrowthTreeV0,
    eta: f64,
    smoothing: f64,
    floor: f64,
}
#[derive(Serialize, Deserialize)]
struct Member {
    layers: WireVec<Layer>,
    validation: WireVec<f64>,
}
#[derive(Serialize, Deserialize)]
struct Fitted {
    base: Base,
    target: WireString,
    axes: PredictionSchemaV0,
    physical: WireVec<Physical>,
    roots: WireVec<RootRule>,
    members: WireVec<Member>,
}
#[derive(Serialize, Deserialize)]
struct Artifact {
    provenance: ProvenanceV0,
    profile: u8,
    params: Params,
    fitted: Option<Fitted>,
    col_subsample_per_tree: Option<f64>,
}

fn fitted_schema(m: &FlowPartitionTree) -> Result<(PredictionSchema, Vec<Physical>), SaveError> {
    let schema = m
        .feature_schema
        .as_ref()
        .ok_or_else(|| SaveError::not_representable("missing feature schema"))?;
    let labels = m
        .feature_category_labels
        .as_ref()
        .ok_or_else(|| SaveError::not_representable("missing categorical dictionaries"))?;
    let mut axes = Vec::new();
    let mut physical = Vec::new();
    for (name, dtype) in schema.iter() {
        physical.push(Physical::encode(dtype)?);
        let logical = m
            .dtype_overrides
            .get(name.as_str())
            .copied()
            .unwrap_or_else(|| match dtype {
                DataType::Categorical(_, _) | DataType::Enum(_, _) | DataType::String => {
                    LogicalDType::Categorical
                }
                DataType::Int32 | DataType::Int64 => LogicalDType::Integer,
                _ => LogicalDType::Continuous,
            });
        axes.push(AxisSpec {
            name: name.to_string(),
            role: AxisRole::Feature,
            dtype: logical,
            categories: labels
                .get(name.as_str())
                .cloned()
                .unwrap_or_default()
                .into_boxed_slice(),
        });
    }
    axes.push(AxisSpec {
        name: crate::flow::flow_target_name().into(),
        role: AxisRole::Target,
        dtype: LogicalDType::Continuous,
        categories: Box::default(),
    });
    Ok((
        PredictionSchema::try_from_axes(axes, &LoadOptions::default())
            .map_err(SaveError::not_representable)?,
        physical,
    ))
}

impl Fitted {
    fn encode(m: &FlowPartitionTree) -> Result<Option<Self>, SaveError> {
        if m.members.is_empty() {
            if m.base_cdf.is_some()
                || m.target_kind.is_some()
                || m.y_col.is_some()
                || m.feature_schema.is_some()
                || m.feature_category_labels.is_some()
            {
                return Err(SaveError::not_representable("incomplete Flow fitted state"));
            }
            return Ok(None);
        }
        let base = m
            .base_cdf
            .as_ref()
            .ok_or_else(|| SaveError::not_representable("missing outcome base"))?;
        let target = m
            .y_col
            .clone()
            .ok_or_else(|| SaveError::not_representable("missing fitted outcome name"))?;
        let (axes, physical) = fitted_schema(m)?;
        let ids = axes
            .axes()
            .iter()
            .enumerate()
            .map(|(i, a)| Ok((a.name.as_str(), index(i)?)))
            .collect::<Result<HashMap<_, _>, SaveError>>()?;
        let mut roots = Vec::new();
        let mut root_ids = HashMap::new();
        let mut members = Vec::new();
        for member in &m.members {
            let mut layers = Vec::new();
            for layer in &member.layers {
                let tree = &layer.tree;
                let root = tree
                    .nodes
                    .first()
                    .ok_or_else(|| SaveError::not_representable("empty layer tree"))?;
                let mut root_refs = Vec::new();
                for (i, a) in axes.axes().iter().enumerate() {
                    if let Some(rule) = root.cell.get_rule(&a.name) {
                        let rule = CompactRuleV0::try_from_runtime(
                            &CompactRule::try_from_dyn_rule(rule)?,
                        )?;
                        let axis = index(i)?;
                        let key = (
                            axis,
                            bincode::serialize(&rule).map_err(SaveError::not_representable)?,
                        );
                        let id = match root_ids.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let id = index(roots.len())?;
                                roots.push(RootRule { axis, rule });
                                *e.insert(id)
                            }
                        };
                        root_refs.push(id);
                    }
                }
                if root_refs.len() != root.cell.rules.len() {
                    return Err(SaveError::not_representable("unknown layer root axis"));
                }
                layers.push(Layer {
                    root: root_refs.into(),
                    tree: GrowthTreeV0::encode(tree, &ids)?,
                    eta: layer.eta,
                    smoothing: layer.smoothing_lambda,
                    floor: layer.density_floor,
                });
            }
            members.push(Member {
                layers: layers.into(),
                validation: member.validation_losses.clone().into(),
            });
        }
        Ok(Some(Self {
            base: Base::encode(base),
            target: target.into(),
            axes: PredictionSchemaV0::try_from_runtime(&axes)?,
            physical: physical.into(),
            roots: roots.into(),
            members: members.into(),
        }))
    }

    fn restore(
        self,
        m: &mut FlowPartitionTree,
        o: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<(), LoadError> {
        let layers = self
            .members
            .iter()
            .fold(0u64, |n, s| n.saturating_add(s.layers.len() as u64));
        let nodes = self
            .members
            .iter()
            .flat_map(|s| s.layers.iter())
            .fold(0u64, |n, l| n.saturating_add(l.tree.node_count() as u64));
        for (count, limit) in [
            (self.members.len() as u64, o.max_members as u64),
            (layers, o.max_members as u64),
            (nodes, o.max_nodes as u64),
        ] {
            if count > limit {
                return Err(LoadError::SizeLimitExceeded {
                    limit,
                    actual: count,
                });
            }
        }
        if self.members.is_empty() {
            return Err(invalid_artifact(
                "members",
                "a fitted ensemble must contain at least one member",
            ));
        }
        let axes = self.axes.into_runtime_with_budget(o, budget)?;
        let features = self.physical.len();
        if axes.axes().len() != features + 1
            || !axes.axes()[..features]
                .iter()
                .all(|a| a.role == AxisRole::Feature)
            || axes.axes().last().is_none_or(|a| {
                a.name != crate::flow::flow_target_name()
                    || a.role != AxisRole::Target
                    || a.dtype != LogicalDType::Continuous
            })
        {
            return Err(invalid_artifact(
                "schema",
                "expected feature axes followed by the scalar transport coordinate",
            ));
        }
        let mut labels = HashMap::new();
        let mut physical = Schema::default();
        for (a, p) in axes.axes().iter().zip(self.physical.into_inner()) {
            let cost = a
                .categories
                .iter()
                .fold(256 + a.name.len() as u64, |sum, v| {
                    sum.saturating_add(64 + v.len() as u64)
                });
            budget.charge_bytes(cost)?;
            if a.dtype == LogicalDType::Categorical {
                labels.insert(a.name.clone(), a.categories.to_vec());
            }
            physical.insert(a.name.as_str().into(), p.decode(budget)?);
        }

        let base = self.base.decode()?;
        let kind = match &base {
            FlowOutcomeBase::Continuous(_) => FlowTargetKind::Continuous,
            FlowOutcomeBase::Quantized(b) => FlowTargetKind::QuantizedContinuous {
                resolution: b.resolution(),
                domain_idx: b.domain_indices(),
            },
        };
        budget.charge_items::<(u32, CompactRule)>(self.roots.len())?;
        let roots = self
            .roots
            .into_inner()
            .into_iter()
            .map(|entry| {
                let a = axes
                    .axis(entry.axis)
                    .ok_or_else(|| invalid_artifact("root.axis", "unknown axis"))?;
                let rule = entry.rule.into_runtime(budget)?;
                rule.validate_for_axis(a, "root")?;
                Ok((entry.axis, rule))
            })
            .collect::<Result<Vec<_>, LoadError>>()?;

        budget.charge_items::<FlowMember>(self.members.len())?;
        let mut members = Vec::with_capacity(self.members.len());
        for member in self.members.into_inner() {
            if member.layers.is_empty()
                || !member.validation.is_empty() && member.validation.len() < member.layers.len()
                || member.validation.iter().any(|v| !v.is_finite())
            {
                return Err(invalid_artifact(
                    "member",
                    "invalid retained layers or attempted validation scores",
                ));
            }
            budget.charge_items::<FlowLayer>(member.layers.len())?;
            let mut layers = Vec::with_capacity(member.layers.len());
            for layer in member.layers.into_inner() {
                if !(layer.eta > 0. && layer.eta <= 1.)
                    || ![layer.smoothing, layer.floor]
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.)
                {
                    return Err(invalid_artifact(
                        "layer",
                        "invalid transport rate, smoothing or density floor",
                    ));
                }
                let mut root = Cell::new();
                let mut prev = None;
                for id in layer.root.into_inner() {
                    let (i, rule) = roots
                        .get(id as usize)
                        .ok_or_else(|| invalid_artifact("layer.root", "invalid root rule ID"))?;
                    if prev.is_some_and(|j| j >= *i) {
                        return Err(invalid_artifact(
                            "layer.root",
                            "root axes must be unique and ordered",
                        ));
                    }
                    prev = Some(*i);
                    let a = &axes.axes()[*i as usize];
                    let cost = a.categories.iter().fold(256 + a.name.len() as u64, |s, v| {
                        s.saturating_add(256 + 2 * v.len() as u64)
                    });
                    budget.charge_bytes(cost)?;
                    root.set_rule(&a.name, rule.to_dyn_rule(a, "layer.root")?);
                }
                if prev != Some(features as u32)
                    || !(root.target_volume() > 0. && root.target_volume().is_finite())
                {
                    return Err(invalid_artifact(
                        "layer.root",
                        "expected finite positive target interval",
                    ));
                }
                let tree = layer.tree.decode(
                    root,
                    |_| None,
                    |i| {
                        axes.axis(i).map(|a| {
                            (
                                a.name.as_str(),
                                if a.role == AxisRole::Target {
                                    SplitKind::YSplit
                                } else {
                                    SplitKind::XSplit
                                },
                            )
                        })
                    },
                    budget,
                )?;
                layers.push(FlowLayer::new(
                    tree,
                    layer.eta,
                    layer.smoothing,
                    layer.floor,
                ));
            }
            members.push(FlowMember {
                layers,
                validation_losses: member.validation.into_inner(),
                #[cfg(feature = "flow-fit-telemetry")]
                fit_telemetry: Vec::new(),
            });
        }
        m.base_cdf = Some(base);
        m.target_kind = Some(kind);
        m.y_col = Some(self.target.into_inner());
        m.members = members;
        m.feature_schema = Some(physical);
        m.feature_category_labels = Some(labels);
        Ok(())
    }
}

const SCHEMA_VERSION: u32 = 1;

impl ModelPersistence for FlowPartitionTree {
    const MODEL_KIND: ModelKind = ModelKind::FlowPartitionTree;
    fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        let dto = Artifact {
            provenance: ProvenanceV0::current(),
            profile: profile_id(options.profile),
            params: Params::encode(self)?,
            fitted: Fitted::encode(self)?,
            col_subsample_per_tree: self.col_subsample_per_tree,
        };
        encode_enveloped(Self::MODEL_KIND, SCHEMA_VERSION, &dto, options)
    }

    fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError> {
        let (dto, header, mut budget) =
            decode_model::<Artifact>(bytes, Self::MODEL_KIND, SCHEMA_VERSION, &options)?;
        validate_payload_profile(dto.profile, header.profile)?;
        dto.provenance.validate()?;
        let mut m = dto
            .params
            .decode(&options, &mut budget, dto.col_subsample_per_tree)?;
        if let Some(f) = dto.fitted {
            f.restore(&mut m, &options, &mut budget)?;
        }
        Ok(m)
    }
}
impl FlowPartitionTree {
    pub fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        <Self as ModelPersistence>::to_bytes(self, options)
    }
    pub fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError> {
        <Self as ModelPersistence>::from_bytes(bytes, options)
    }
    pub fn save(&self, path: impl AsRef<Path>, options: ArtifactOptions) -> Result<(), SaveError> {
        write_artifact_file(path.as_ref(), &self.to_bytes(options)?)
    }
    pub fn load(path: impl AsRef<Path>, options: LoadOptions) -> Result<Self, LoadError> {
        Self::from_bytes(&read_artifact_file(path.as_ref(), &options)?, options)
    }
}
