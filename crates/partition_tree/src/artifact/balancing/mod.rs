//! Balancing model artifacts. A forest shares axis dictionaries, its empirical outcome table,
//! and root geometry. Each member stores its own ordered cuts and reference masses.
use crate::artifact::{
    ArtifactOptions, LoadError, LoadOptions, ModelKind, ModelPersistence,
    SaveError,
    codec::{decode_model, encode_enveloped},
    model::{
        ProvenanceV0, invalid_artifact, profile_id, read_artifact_file, validate_payload_profile,
        write_artifact_file,
    },
    partition_options::{FitOptions, base_loss},
    tree::{
        growth_v0::{GrowthTreeV0, cell_clone_cost, index},
        v0::{
            CompactRuleV0, DTypeOverrideV0, LossSpecV0, PredictionSchemaV0,
            dtype_overrides_from_runtime, dtype_overrides_into_runtime,
        },
    },
    wire::{LoadBudget, WireString, WireVec},
};
use crate::{
    Cell, LogicalDType,
    estimators::{BalancingPartitionForest, BalancingPartitionTree},
    mutual_information::{
        CoordinateOrder, ReferencePartitionSummary, TargetReference, compare_atoms,
    },
    predict::{AxisRole, AxisSpec, CompactRule, PredictionSchema, TargetReferenceSummary},
    rule::DynValue,
    split_result::SplitKind,
    tree::Tree,
};
use polars::prelude::{Categories, DataType, FrozenCategories, Schema};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

#[derive(Serialize, Deserialize)]
struct Params {
    max_leaves: Option<u64>,
    max_exploration_rounds: u64,
    min_samples_xy: f64,
    min_samples_x: f64,
    min_samples_y: f64,
    min_samples_split: f64,
    min_gain: f64,
    max_depth: u64,
    row_subsampling_per_tree: Option<f64>,
    row_subsampling_per_tree_with_replacement: bool,
    col_subsample_per_node: Option<f64>,
    max_candidate_split_points: Option<u64>,
    x_max_bins: Option<u64>,
    y_max_bins: Option<u64>,
    normalization: WireString,
    loss: LossSpecV0,
    dtype_overrides: WireVec<DTypeOverrideV0>,
    fit: FitOptions,
}
fn size(n: u64) -> Result<usize, LoadError> {
    usize::try_from(n)
        .map_err(|_| invalid_artifact("params", "value exceeds this platform's index width"))
}
macro_rules! params {
    ($m:expr) => {{
        let m = $m;
        m.build_config_for_validation()
            .map_err(SaveError::not_representable)?;
        Params {
            max_leaves: m.max_leaves.map(|x| x as u64),
            max_exploration_rounds: m.max_exploration_rounds as u64,
            min_samples_xy: m.min_samples_xy,
            min_samples_x: m.min_samples_x,
            min_samples_y: m.min_samples_y,
            min_samples_split: m.min_samples_split,
            min_gain: m.min_gain,
            max_depth: m.max_depth as u64,
            row_subsampling_per_tree: m.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: m.row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: m.col_subsample_per_node,
            max_candidate_split_points: m.max_candidate_split_points.map(|x| x as u64),
            x_max_bins: m.x_max_bins.map(|x| x as u64),
            y_max_bins: m.y_max_bins.map(|x| x as u64),
            normalization: m.normalization.clone().into(),
            loss: LossSpecV0::try_from_runtime(base_loss(m.loss.as_deref()))?,
            dtype_overrides: dtype_overrides_from_runtime(&m.dtype_overrides)?,
            fit: FitOptions::from_runtime(
                m.max_x_splits,
                m.max_y_splits,
                &m.n_jobs,
                m.loss.as_deref(),
            )?,
        }
    }};
}
macro_rules! restore_params {
    ($m:expr,$p:expr,$o:expr,$b:expr) => {{
        let m = &mut $m;
        let p = $p;
        m.max_leaves = p.max_leaves.map(size).transpose()?;
        m.max_exploration_rounds = size(p.max_exploration_rounds)?;
        m.min_samples_xy = p.min_samples_xy;
        m.min_samples_x = p.min_samples_x;
        m.min_samples_y = p.min_samples_y;
        m.min_samples_split = p.min_samples_split;
        m.min_gain = p.min_gain;
        m.max_depth = size(p.max_depth)?;
        m.row_subsampling_per_tree = p.row_subsampling_per_tree;
        m.row_subsampling_per_tree_with_replacement = p.row_subsampling_per_tree_with_replacement;
        m.col_subsample_per_node = p.col_subsample_per_node;
        m.max_candidate_split_points = p.max_candidate_split_points.map(size).transpose()?;
        m.x_max_bins = p.x_max_bins.map(size).transpose()?;
        m.y_max_bins = p.y_max_bins.map(size).transpose()?;
        m.normalization = p.normalization.into_inner();
        m.loss = p.loss.into_runtime($b)?;
        m.dtype_overrides = dtype_overrides_into_runtime(p.dtype_overrides, $o, $b)?;
        p.fit.restore(
            &mut m.max_x_splits,
            &mut m.max_y_splits,
            &mut m.n_jobs,
            &mut m.loss,
        )?;
        m.build_config_for_validation()
            .map_err(|e| invalid_artifact("params", e))?;
    }};
}

#[derive(Serialize, Deserialize)]
enum Physical {
    F32,
    F64,
    I32,
    I64,
    String,
    Enum,
    Categorical,
    Null,
}
impl Physical {
    fn encode(d: &DataType) -> Result<Self, SaveError> {
        Ok(match d {
            DataType::Float32 => Self::F32,
            DataType::Float64 => Self::F64,
            DataType::Int32 => Self::I32,
            DataType::Int64 => Self::I64,
            DataType::String => Self::String,
            DataType::Enum(..) => Self::Enum,
            DataType::Categorical(..) => Self::Categorical,
            DataType::Null => Self::Null,
            _ => {
                return Err(SaveError::not_representable(format!(
                    "unsupported fitted dtype {d:?}"
                )));
            }
        })
    }
    fn decode(self, axis: &AxisSpec) -> Result<DataType, LoadError> {
        Ok(match self {
            Self::F32 => DataType::Float32,
            Self::F64 => DataType::Float64,
            Self::I32 => DataType::Int32,
            Self::I64 => DataType::Int64,
            Self::String => DataType::String,
            Self::Null => DataType::Null,
            Self::Enum => DataType::from_frozen_categories(
                FrozenCategories::new(axis.categories.iter().map(String::as_str))
                    .map_err(|e| invalid_artifact("schema.categories", e.to_string()))?,
            ),
            Self::Categorical => DataType::from_categories(Categories::global()),
        })
    }
}

#[derive(Serialize, Deserialize)]
enum Value {
    Continuous(f64),
    Integer(i64),
    Category(u32),
}
#[derive(Serialize, Deserialize)]
struct Atoms {
    axes: WireVec<u32>,
    rows: WireVec<WireVec<Option<Value>>>,
    weights: WireVec<f64>,
}

impl Atoms {
    fn encode(table: &TargetReference, ids: &HashMap<&str, u32>) -> Result<Self, SaveError> {
        let axes = table
            .columns
            .iter()
            .map(|(n, _)| {
                ids.get(n.as_str())
                    .copied()
                    .ok_or_else(|| SaveError::not_representable("unknown empirical reference axis"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rows = table
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| {
                        v.as_ref()
                            .map(|v| {
                                Ok(match v {
                                    DynValue::Continuous(v) => Value::Continuous(*v),
                                    DynValue::Integer(v) => Value::Integer(*v),
                                    DynValue::Categorical(v) => Value::Category(index(*v)?),
                                })
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, SaveError>>()
                    .map(WireVec::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            axes: axes.into(),
            rows: rows.into(),
            weights: table.weights.clone().into(),
        })
    }
    fn decode(
        self,
        schema: &PredictionSchema,
        b: &mut LoadBudget,
    ) -> Result<Arc<TargetReference>, LoadError> {
        let target_count = schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target)
            .count();
        if self.axes.len() != target_count
            || self.rows.is_empty()
            || self.weights.len() != self.rows.len()
            || !self.weights.iter().all(|v| v.is_finite() && *v > 0.)
        {
            return Err(invalid_artifact(
                "fitted.reference",
                "invalid target dimensions or weights",
            ));
        }
        let total = self.weights.iter().sum::<f64>();
        if (total - 1.).abs() > 1e-10 + (self.weights.len() as f64) * f64::EPSILON {
            return Err(invalid_artifact(
                "fitted.reference",
                "outcome weights must sum to one",
            ));
        }
        b.charge_items::<(String, LogicalDType)>(target_count)?;
        b.charge_items::<usize>(target_count.saturating_mul(6))?;
        let mut seen = HashSet::new();
        let mut axes = Vec::with_capacity(target_count);
        let mut columns = Vec::with_capacity(target_count);
        for id in self.axes.into_inner() {
            let axis = schema
                .axis(id)
                .filter(|a| a.role == AxisRole::Target && seen.insert(id))
                .ok_or_else(|| {
                    invalid_artifact("fitted.reference.axes", "expected distinct target axes")
                })?;
            b.charge_bytes(axis.name.len() as u64)?;
            columns.push((axis.name.clone(), axis.dtype));
            axes.push(axis);
        }
        b.charge_items::<Vec<Option<DynValue>>>(self.rows.len())?;
        let mut rows: Vec<Vec<Option<DynValue>>> = Vec::with_capacity(self.rows.len());
        for row in self.rows.into_inner() {
            if row.len() != axes.len() {
                return Err(invalid_artifact(
                    "fitted.reference.row",
                    "incorrect tuple width",
                ));
            }
            b.charge_items::<Option<DynValue>>(row.len())?;
            let row = row
                .into_inner()
                .into_iter()
                .zip(&axes)
                .map(|(v, a)| match (v, a.dtype) {
                    (None, _) => Ok(None),
                    (Some(Value::Continuous(v)), LogicalDType::Continuous) if v.is_finite() => {
                        Ok(Some(DynValue::Continuous(v)))
                    }
                    (Some(Value::Continuous(v)), LogicalDType::QuantizedContinuous(s))
                        if s.quantize_value(v).is_ok() =>
                    {
                        Ok(Some(DynValue::Continuous(v)))
                    }
                    (Some(Value::Integer(v)), LogicalDType::Integer) => {
                        Ok(Some(DynValue::Integer(v)))
                    }
                    (Some(Value::Category(v)), LogicalDType::Categorical)
                        if (v as usize) < a.categories.len() =>
                    {
                        Ok(Some(DynValue::Categorical(v as usize)))
                    }
                    _ => Err(invalid_artifact(
                        "fitted.reference.row",
                        "atom disagrees with fitted axis",
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if rows
                .last()
                .is_some_and(|prev| !compare_atoms(prev, &row).is_lt())
            {
                return Err(invalid_artifact(
                    "fitted.reference.rows",
                    "atoms must be strictly ordered",
                ));
            }
            rows.push(row);
        }
        b.charge_arc::<TargetReference>()?;
        Ok(Arc::new(TargetReference {
            cumulative_weights: Default::default(),
            columns,
            rows,
            weights: self.weights.into_inner(),
        }))
    }
}

#[derive(Serialize, Deserialize)]
enum Moment {
    First(f64),
    Categories(WireVec<f64>),
}
#[derive(Serialize, Deserialize)]
struct Summary {
    mass: f64,
    moments: WireVec<Moment>,
}
impl Summary {
    fn encode(r: &TargetReferenceSummary, targets: &[&AxisSpec]) -> Result<Self, SaveError> {
        let moments = targets
            .iter()
            .map(|a| {
                if a.dtype == LogicalDType::Categorical {
                    r.categorical_masses
                        .get(&a.name)
                        .map(|v| Moment::Categories(v.clone().into()))
                } else {
                    r.numeric_first_moments
                        .get(&a.name)
                        .copied()
                        .map(Moment::First)
                }
                .ok_or_else(|| SaveError::not_representable("missing target reference moment"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            mass: r.mass,
            moments: moments.into(),
        })
    }
    fn decode(
        self,
        axes: &[&AxisSpec],
        budget: &mut LoadBudget,
    ) -> Result<TargetReferenceSummary, LoadError> {
        if !self.mass.is_finite() || self.mass < 0. || self.moments.len() != axes.len() {
            return Err(invalid_artifact(
                "member.reference",
                "invalid probability mass or target count",
            ));
        }
        let mut r = TargetReferenceSummary {
            mass: self.mass,
            ..Default::default()
        };
        for (m, a) in self.moments.into_inner().into_iter().zip(axes) {
            budget.charge_bytes(256 + a.name.len() as u64)?;
            match m {
                Moment::First(v) if a.dtype != LogicalDType::Categorical && v.is_finite() => {
                    r.numeric_first_moments.insert(a.name.clone(), v);
                }
                Moment::Categories(values)
                    if a.dtype == LogicalDType::Categorical
                        && values.len() == a.categories.len()
                        && values.iter().all(|v| v.is_finite() && *v >= 0.) =>
                {
                    r.categorical_masses
                        .insert(a.name.clone(), values.into_inner());
                }
                _ => {
                    return Err(invalid_artifact(
                        "member.reference.moment",
                        "invalid target moment",
                    ));
                }
            }
        }
        Ok(r)
    }
}
fn summary_cost(r: &TargetReferenceSummary) -> u64 {
    r.numeric_first_moments
        .keys()
        .map(|n| 256 + n.len() as u64)
        .chain(
            r.categorical_masses
                .iter()
                .map(|(n, v)| 256 + n.len() as u64 + 8 * v.len() as u64),
        )
        .sum()
}
#[derive(Serialize, Deserialize)]
struct Member {
    tree: GrowthTreeV0,
    total_weight: f64,
    reference: WireVec<Summary>,
}
impl Member {
    fn encode(
        tree: &Tree,
        r: &ReferencePartitionSummary,
        axes: &[&AxisSpec],
        ids: &HashMap<&str, u32>,
    ) -> Result<Self, SaveError> {
        if r.nodes.len() != tree.nodes.len() {
            return Err(SaveError::not_representable(
                "reference and tree arena sizes disagree",
            ));
        }
        let reference = tree
            .nodes
            .iter()
            .zip(&r.nodes)
            .filter(|(node, _)| {
                node.parent.is_none_or(|p| {
                    tree.nodes
                        .get(p)
                        .is_some_and(|n| n.split_kind == Some(SplitKind::YSplit))
                })
            })
            .map(|(_, r)| Summary::encode(r, axes))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            tree: GrowthTreeV0::encode(tree, ids)?,
            total_weight: r.total_weight,
            reference: reference.into(),
        })
    }
    fn decode(
        self,
        root: &Cell,
        schema: &PredictionSchema,
        targets: &[&AxisSpec],
        b: &mut LoadBudget,
    ) -> Result<(Tree, ReferencePartitionSummary), LoadError> {
        if !self.total_weight.is_finite() || self.total_weight <= 0. {
            return Err(invalid_artifact(
                "member.total_weight",
                "expected finite positive weight",
            ));
        }
        b.charge_bytes(cell_clone_cost(root))?;
        let tree = self.tree.decode(
            root.clone(),
            |_| None,
            |id| {
                schema.axis(id).map(|a| {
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
            b,
        )?;
        b.charge_items::<TargetReferenceSummary>(tree.nodes.len())?;
        let mut source = self.reference.into_inner().into_iter();
        let mut summaries = Vec::<TargetReferenceSummary>::with_capacity(tree.nodes.len());
        for node in &tree.nodes {
            let r = match node.parent {
                Some(p) if tree.nodes[p].split_kind == Some(SplitKind::XSplit) => {
                    b.charge_bytes(summary_cost(&summaries[p]))?;
                    summaries[p].clone()
                }
                _ => source
                    .next()
                    .ok_or_else(|| {
                        invalid_artifact("member.reference", "missing target-cell reference")
                    })?
                    .decode(targets, b)?,
            };
            summaries.push(r);
        }
        if source.next().is_some() {
            return Err(invalid_artifact(
                "member.reference",
                "unused target-cell reference",
            ));
        }
        Ok((
            tree,
            ReferencePartitionSummary {
                total_weight: self.total_weight,
                nodes: summaries,
            },
        ))
    }
}
#[derive(Serialize, Deserialize)]
struct Fitted {
    schema: PredictionSchemaV0,
    physical: WireVec<Physical>,
    root: WireVec<CompactRuleV0>,
    members: WireVec<Member>,
    target_reference: Atoms,
    empirical_mi: f64,
}
struct Restored {
    schema: Schema,
    labels: HashMap<String, Vec<String>>,
    trees: Vec<Tree>,
    references: Vec<ReferencePartitionSummary>,
    orders: Vec<CoordinateOrder>,
    target_reference: Arc<TargetReference>,
    empirical_mi: f64,
}
impl Fitted {
    fn encode(
        trees: &[Tree],
        refs: &[ReferencePartitionSummary],
        schema: &Schema,
        labels: &HashMap<String, Vec<String>>,
        atoms: Option<&TargetReference>,
        empirical_mi: f64,
    ) -> Result<Self, SaveError> {
        let root = &trees
            .first()
            .and_then(|t| t.nodes.first())
            .ok_or_else(|| SaveError::not_representable("empty fitted forest"))?
            .cell;
        if trees.len() != refs.len() {
            return Err(SaveError::not_representable(
                "member and reference counts disagree",
            ));
        }
        let mut axes = Vec::with_capacity(schema.len());
        let mut physical = Vec::with_capacity(schema.len());
        let mut root_rules = Vec::with_capacity(schema.len());
        for (name, d) in schema.iter() {
            let name = name.as_str();
            let r = root
                .get_rule(name)
                .ok_or_else(|| SaveError::not_representable("missing fitted axis rule"))?;
            let dtype = BalancingPartitionTree::rule_logical_dtype(r)
                .map_err(|e| SaveError::not_representable(format!("{e:?}")))?;
            axes.push(AxisSpec {
                name: name.to_owned(),
                dtype,
                role: if name.starts_with(crate::conf::TARGET_PREFIX) {
                    AxisRole::Target
                } else {
                    AxisRole::Feature
                },
                categories: labels
                    .get(name)
                    .cloned()
                    .unwrap_or_default()
                    .into_boxed_slice(),
            });
            physical.push(Physical::encode(d)?);
            root_rules.push(CompactRuleV0::try_from_runtime(
                &CompactRule::try_from_dyn_rule(r)?,
            )?);
        }
        let schema = PredictionSchema::try_from_axes(axes, &LoadOptions::default())
            .map_err(SaveError::not_representable)?;
        let targets = schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target)
            .collect::<Vec<_>>();
        let ids = schema
            .axes()
            .iter()
            .enumerate()
            .map(|(i, a)| Ok((a.name.as_str(), index(i)?)))
            .collect::<Result<HashMap<_, _>, SaveError>>()?;
        let members = trees
            .iter()
            .zip(refs)
            .map(|(t, r)| Member::encode(t, r, &targets, &ids))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            schema: PredictionSchemaV0::try_from_runtime(&schema)?,
            physical: physical.into(),
            root: root_rules.into(),
            members: members.into(),
            target_reference: Atoms::encode(
                atoms.ok_or_else(|| SaveError::not_representable("missing fitted target atoms"))?,
                &ids,
            )?,
            empirical_mi,
        })
    }
    fn decode(self, o: &LoadOptions, b: &mut LoadBudget) -> Result<Restored, LoadError> {
        if self.members.is_empty() || !self.empirical_mi.is_finite() {
            return Err(invalid_artifact(
                "fitted.members",
                "empty forest or nonfinite empirical information",
            ));
        }
        let count = self.members.len() as u64;
        if count > o.max_members.into() {
            return Err(LoadError::SizeLimitExceeded {
                limit: o.max_members.into(),
                actual: count,
            });
        }
        let nodes = self
            .members
            .iter()
            .fold(0u64, |n, m| n.saturating_add(m.tree.node_count() as u64));
        if nodes > o.max_nodes.into() {
            return Err(LoadError::SizeLimitExceeded {
                limit: o.max_nodes.into(),
                actual: nodes,
            });
        }
        let schema = self.schema.into_runtime_with_budget(o, b)?;
        if self.root.len() != schema.axes().len()
            || self.physical.len() != schema.axes().len()
            || !schema.axes().iter().any(|a| a.role == AxisRole::Target)
        {
            return Err(invalid_artifact(
                "fitted.schema",
                "invalid root or target dimensions",
            ));
        }
        let mut physical_schema = Schema::default();
        let mut labels = HashMap::new();
        let mut root = Cell::new();
        for ((a, r), physical) in schema
            .axes()
            .iter()
            .zip(self.root.into_inner())
            .zip(self.physical.into_inner())
        {
            if (a.role == AxisRole::Target) != a.name.starts_with(crate::conf::TARGET_PREFIX) {
                return Err(invalid_artifact(
                    "fitted.schema",
                    "target role disagrees with axis name",
                ));
            }
            let labels_size = a
                .categories
                .iter()
                .fold(0u64, |s, l| s.saturating_add(128 + l.len() as u64));
            b.charge_bytes(
                512u64
                    .saturating_add(5 * a.name.len() as u64)
                    .saturating_add(labels_size.saturating_mul(4)),
            )?;
            physical_schema.insert(a.name.as_str().into(), physical.decode(a)?);
            let rule = r.into_runtime(b)?.to_dyn_rule(a, "fitted.root")?;
            root.set_rule(&a.name, rule);
            if a.dtype == LogicalDType::Categorical {
                labels.insert(a.name.clone(), a.categories.to_vec());
            }
        }
        let target_reference = self.target_reference.decode(&schema, b)?;
        b.charge_items::<&AxisSpec>(schema.axes().len().saturating_mul(2))?;
        let targets = schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target)
            .collect::<Vec<_>>();
        let features = schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Feature)
            .collect::<Vec<_>>();
        let mut order = CoordinateOrder {
            columns: Vec::new(),
            kinds: Vec::new(),
        };
        let order_size = schema
            .axes()
            .iter()
            .fold(0u64, |s, a| s.saturating_add(96 + a.name.len() as u64));
        b.charge_bytes(order_size.saturating_mul(count.saturating_add(1)))?;
        for i in 0..features.len().max(targets.len()) {
            for (axis, kind) in [
                (features.get(i), SplitKind::XSplit),
                (targets.get(i), SplitKind::YSplit),
            ] {
                if let Some(a) = axis {
                    order.columns.push(a.name.clone());
                    order.kinds.push(kind);
                }
            }
        }
        b.charge_items::<(Tree, ReferencePartitionSummary, CoordinateOrder)>(self.members.len())?;
        let mut trees = Vec::with_capacity(self.members.len());
        let mut references = Vec::with_capacity(self.members.len());
        let orders = vec![order; self.members.len()];
        for m in self.members.into_inner() {
            let (t, r) = m.decode(&root, &schema, &targets, b)?;
            trees.push(t);
            references.push(r);
        }
        Ok(Restored {
            schema: physical_schema,
            labels,
            trees,
            references,
            orders,
            target_reference,
            empirical_mi: self.empirical_mi,
        })
    }
}
#[derive(Serialize, Deserialize)]
struct TreeRecord {
    provenance: ProvenanceV0,
    profile: u8,
    params: Params,
    seed: Option<u64>,
    fitted: Option<Fitted>,
}
#[derive(Serialize, Deserialize)]
struct ForestRecord {
    provenance: ProvenanceV0,
    profile: u8,
    params: Params,
    n_estimators: u64,
    seed: Option<u64>,
    mean: WireString,
    xy_weight_mean: f64,
    fitted: Option<Fitted>,
}

const SCHEMA_VERSION: u32 = 1;

impl ModelPersistence for BalancingPartitionTree {
    const MODEL_KIND: ModelKind = ModelKind::BalancingPartitionTree;
    fn to_bytes(&self, o: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        let fitted = match (
            &self.tree,
            &self.reference,
            &self.schema,
            &self.cat_labels,
            self.empirical_mi,
        ) {
            (Some(t), Some(r), Some(s), Some(l), Some(mi)) => Some(Fitted::encode(
                std::slice::from_ref(t),
                std::slice::from_ref(r),
                s,
                l,
                self.target_reference.as_deref(),
                mi,
            )?),
            (None, None, None, None, None) => None,
            _ => {
                return Err(SaveError::not_representable(
                    "incomplete fitted Balancing tree",
                ));
            }
        };
        let a = TreeRecord {
            provenance: ProvenanceV0::current(),
            profile: profile_id(o.profile),
            params: params!(self),
            seed: self.seed,
            fitted,
        };
        encode_enveloped(Self::MODEL_KIND, SCHEMA_VERSION, &a, o)
    }
    fn from_bytes(bytes: &[u8], o: LoadOptions) -> Result<Self, LoadError> {
        let (a, header, mut b) =
            decode_model::<TreeRecord>(bytes, Self::MODEL_KIND, SCHEMA_VERSION, &o)?;
        a.provenance.validate()?;
        validate_payload_profile(a.profile, header.profile)?;
        let mut m = Self::with_defaults();
        m.seed = a.seed;
        restore_params!(m, a.params, &o, &mut b);
        if let Some(f) = a.fitted {
            if f.members.len() != 1 {
                return Err(invalid_artifact(
                    "fitted.members",
                    "expected one Balancing tree",
                ));
            }
            let mut f = f.decode(&o, &mut b)?;
            m.tree = f.trees.pop();
            m.reference = f.references.pop();
            m.coordinate_order = f.orders.pop();
            m.empirical_mi = Some(f.empirical_mi);
            m.schema = Some(f.schema);
            m.cat_labels = Some(f.labels);
            m.target_reference = Some(f.target_reference);
        }
        Ok(m)
    }
}
impl ModelPersistence for BalancingPartitionForest {
    const MODEL_KIND: ModelKind = ModelKind::BalancingPartitionForest;
    fn to_bytes(&self, o: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        if self.n_estimators == 0 {
            return Err(SaveError::not_representable(
                "n_estimators must be positive",
            ));
        }
        let fitted = match (
            &self.trees,
            &self.references,
            &self.schema,
            &self.cat_labels,
            self.empirical_mi,
        ) {
            (Some(t), Some(r), Some(s), Some(l), Some(mi)) => Some(Fitted::encode(
                t,
                r,
                s,
                l,
                self.target_reference.as_deref(),
                mi,
            )?),
            (None, None, None, None, None) => None,
            _ => {
                return Err(SaveError::not_representable(
                    "incomplete fitted Balancing forest",
                ));
            }
        };
        let a = ForestRecord {
            provenance: ProvenanceV0::current(),
            profile: profile_id(o.profile),
            params: params!(self),
            seed: self.seed.map(|s| s as u64),
            n_estimators: self.n_estimators as u64,
            mean: self.mean.clone().into(),
            xy_weight_mean: self.xy_weight_mean,
            fitted,
        };
        encode_enveloped(Self::MODEL_KIND, SCHEMA_VERSION, &a, o)
    }
    fn from_bytes(bytes: &[u8], o: LoadOptions) -> Result<Self, LoadError> {
        let (a, header, mut b) =
            decode_model::<ForestRecord>(bytes, Self::MODEL_KIND, SCHEMA_VERSION, &o)?;
        a.provenance.validate()?;
        validate_payload_profile(a.profile, header.profile)?;
        let mut m = Self::with_defaults();
        m.seed = a.seed.map(size).transpose()?;
        m.n_estimators = size(a.n_estimators)?;
        if m.n_estimators == 0 {
            return Err(invalid_artifact(
                "params.n_estimators",
                "expected positive number of estimators",
            ));
        }
        m.mean = a.mean.into_inner();
        if !a.xy_weight_mean.is_finite() || a.xy_weight_mean <= 0. {
            return Err(invalid_artifact(
                "xy_weight_mean",
                "expected finite positive weight mean",
            ));
        }
        m.xy_weight_mean = a.xy_weight_mean;
        restore_params!(m, a.params, &o, &mut b);
        if let Some(f) = a.fitted {
            let f = f.decode(&o, &mut b)?;
            m.trees = Some(f.trees);
            m.references = Some(f.references);
            m.coordinate_orders = Some(f.orders);
            m.empirical_mi = Some(f.empirical_mi);
            m.schema = Some(f.schema);
            m.cat_labels = Some(f.labels);
            m.target_reference = Some(f.target_reference);
        }
        Ok(m)
    }
}
macro_rules! methods {
    ($ty:ty) => {
        impl $ty {
            pub fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
                <Self as ModelPersistence>::to_bytes(self, options)
            }
            pub fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError> {
                <Self as ModelPersistence>::from_bytes(bytes, options)
            }
            pub fn save(
                &self,
                path: impl AsRef<Path>,
                options: ArtifactOptions,
            ) -> Result<(), SaveError> {
                write_artifact_file(path.as_ref(), &self.to_bytes(options)?)
            }
            pub fn load(path: impl AsRef<Path>, options: LoadOptions) -> Result<Self, LoadError> {
                Self::from_bytes(&read_artifact_file(path.as_ref(), &options)?, options)
            }
        }
    };
}
methods!(BalancingPartitionTree);
methods!(BalancingPartitionForest);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empirical_atom_weights_must_be_nonnegative() {
        let original = include_bytes!("../../../tests/data/artifact/balancing_tree.bin");
        let (mut dto, _, _) = decode_model::<TreeRecord>(
            original,
            BalancingPartitionTree::MODEL_KIND,
            SCHEMA_VERSION,
            &LoadOptions::default(),
        )
        .unwrap();
        dto.fitted
            .as_mut()
            .unwrap()
            .target_reference
            .weights[0] = -0.25;
        let bytes = encode_enveloped(
            BalancingPartitionTree::MODEL_KIND,
            SCHEMA_VERSION,
            &dto,
            ArtifactOptions::production(),
        )
        .unwrap();
        assert!(matches!(
            BalancingPartitionTree::from_bytes(&bytes, Default::default()),
            Err(LoadError::InvalidArtifact { path, .. }) if path == "fitted.reference"
        ));
    }
}
