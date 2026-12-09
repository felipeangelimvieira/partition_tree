//! Compact, schema-indexed prediction topology for fitted trees.
//!
//! The builder-facing [`Tree`] remains optimized for fitting and research
//! inspection. This module is the deliberately small runtime boundary used by
//! artifact-backed prediction: topology stores fixed-width IDs, each split
//! stores one owned left-branch rule, and leaf payloads are dense and
//! model-specific.
//!
//! [`PredictionSchema`] is kept outside [`CompactTree`] so a forest can share
//! one axis/category dictionary across all members. Consequently low-level
//! traversal accepts the schema explicitly. Estimator-specific predictors are
//! expected to own both values and expose the higher-level prediction API.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use estimators::PTFrame;
use estimators::api::PredictError;

use crate::artifact::{ExtensionKey, ExtensionKind, LoadError, LoadOptions, SaveError};
use crate::cell::Cell;
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType, NativeDataset};
use crate::rule::{DynRule, DynValue};
use crate::rules::{
    BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval, Rule,
};
use crate::tree::{FittedNode, Tree};

/// Fixed-width index into a [`PredictionSchema`].
pub type AxisId = u32;
/// Fixed-width index into a compact tree's arena.
pub type NodeId = u32;
/// Fixed-width index into a compact tree's dense payload array.
pub type LeafId = u32;

/// Whether an axis is conditioned on at prediction time or belongs to the
/// modeled outcome space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisRole {
    Feature,
    Target,
}

/// One fitted axis in canonical training order.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisSpec {
    pub name: String,
    pub role: AxisRole,
    pub dtype: LogicalDType,
    /// Canonical category-code-to-label dictionary; empty for other dtypes.
    pub categories: Box<[String]>,
}

/// Shared fitted schema used to resolve compact axis IDs by column name.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionSchema {
    axes: Box<[AxisSpec]>,
}

impl PredictionSchema {
    pub(crate) fn validation_scratch_bytes_for_axes(axes: &[AxisSpec]) -> u64 {
        let category_count = axes
            .iter()
            .map(|axis| axis.categories.len())
            .max()
            .unwrap_or(0);
        validation_set_bytes(axes.len()).saturating_add(validation_set_bytes(category_count))
    }

    /// Rebuilds a runtime schema from decoded axis values while enforcing all
    /// fixed-width, uniqueness, and dtype/category invariants.
    pub fn try_from_axes(axes: Vec<AxisSpec>, options: &LoadOptions) -> Result<Self, LoadError> {
        let schema = Self {
            axes: axes.into_boxed_slice(),
        };
        schema.validate(options)?;
        Ok(schema)
    }

    /// Snapshots fitted column order, logical dtypes, target roles, and one
    /// canonical category dictionary per categorical axis.
    ///
    /// No sorting is performed. `dtype_overrides` and `category_labels` are
    /// the fitted metadata captured by estimator data preparation; missing
    /// entries fall back to the already-prepared [`DatasetView`].
    pub fn from_training(
        dataset: &dyn DatasetView,
        dtype_overrides: &HashMap<String, LogicalDType>,
        category_labels: &HashMap<String, Vec<String>>,
    ) -> Result<Self, SaveError> {
        let mut names = HashSet::with_capacity(dataset.n_columns());
        let mut axes = Vec::with_capacity(dataset.n_columns());

        for column in dataset.columns() {
            let name = column.name().to_string();
            if !names.insert(name.clone()) {
                return Err(SaveError::not_representable(format!(
                    "prediction schema contains duplicate axis {name:?}"
                )));
            }

            let dtype = dtype_overrides
                .get(&name)
                .copied()
                .unwrap_or_else(|| column.logical_dtype());
            let categories = match dtype {
                LogicalDType::Categorical => category_labels
                    .get(&name)
                    .cloned()
                    .or_else(|| column.cat_labels().map(<[String]>::to_vec))
                    .unwrap_or_default(),
                _ => Vec::new(),
            };
            axes.push(AxisSpec {
                name,
                role: if column.is_target() {
                    AxisRole::Target
                } else {
                    AxisRole::Feature
                },
                dtype,
                categories: categories.into_boxed_slice(),
            });
        }

        Self::try_from_axes(axes, &LoadOptions::default()).map_err(SaveError::not_representable)
    }

    /// Fitted axes in their original training order.
    pub fn axes(&self) -> &[AxisSpec] {
        &self.axes
    }

    /// Leaf reachability accepts any subset of fitted features.
    pub(crate) fn validate_feature_subset(
        &self,
        input: &HashSet<&str>,
    ) -> Result<(), PredictError> {
        let fitted = self
            .axes
            .iter()
            .filter(|axis| axis.role == AxisRole::Feature)
            .map(|axis| axis.name.as_str());
        let recognized = fitted.clone().filter(|name| input.contains(name)).count();
        if recognized == input.len() {
            return Ok(());
        }

        let omitted: Vec<_> = fitted
            .clone()
            .filter(|name| !input.contains(name))
            .collect();
        let known: HashSet<_> = fitted.collect();
        let unknown: Vec<_> = input
            .iter()
            .copied()
            .filter(|name| !known.contains(name))
            .collect();
        Err(PredictError::InvalidInput(format!(
            "unknown prediction feature columns {unknown:?}, omitted fitted feature columns {omitted:?}"
        )))
    }

    /// Every fitted feature must occur exactly once, in the input or in `over`.
    pub(crate) fn validate_marginal_features(
        &self,
        input: &HashSet<&str>,
        over: &[String],
    ) -> Result<(), PredictError> {
        self.validate_feature_subset(input)?;
        let mut declared = HashSet::with_capacity(over.len());
        for name in over {
            if input.contains(name.as_str()) {
                return Err(PredictError::InvalidInput(format!(
                    "feature {name:?} occurs in both the input and over"
                )));
            }
            if !declared.insert(name.as_str()) {
                return Err(PredictError::InvalidInput(format!(
                    "duplicate feature {name:?} in over"
                )));
            }
        }
        let missing: Vec<_> = self
            .axes
            .iter()
            .filter(|axis| axis.role == AxisRole::Feature)
            .map(|axis| axis.name.as_str())
            .filter(|name| !input.contains(name) && !declared.remove(name))
            .collect();
        if !declared.is_empty() {
            return Err(PredictError::InvalidInput(format!(
                "unknown features in over: {declared:?}"
            )));
        }
        if !missing.is_empty() {
            return Err(PredictError::InvalidInput(format!(
                "missing fitted feature columns {missing:?}. Declare marginalized features with predict_marginal"
            )));
        }
        Ok(())
    }

    pub(crate) fn frame_query(
        &self,
        x: &estimators::PTFrame,
        over: Option<&[String]>,
    ) -> Result<crate::dataset_view::NativeDataset, PredictError> {
        let fields = x.batch().schema_ref().fields();
        let names = fields.iter().map(|field| field.name().as_str()).collect();
        match over {
            Some(over) => self.validate_marginal_features(&names, over)?,
            None => self.validate_feature_subset(&names)?,
        }
        self.query_dataset(x, &HashMap::new())
    }

    pub(crate) fn query_dataset(
        &self,
        frame: &PTFrame,
        dtype_overrides: &HashMap<String, LogicalDType>,
    ) -> Result<NativeDataset, PredictError> {
        let supplied = self
            .axes()
            .iter()
            .filter(|axis| frame.batch().column_by_name(&axis.name).is_some());
        let labels = supplied
            .clone()
            .filter(|axis| axis.dtype == LogicalDType::Categorical)
            .map(|axis| (axis.name.clone(), axis.categories.to_vec()))
            .collect();
        let overrides = supplied
            .filter(|axis| {
                axis.role == AxisRole::Feature || dtype_overrides.contains_key(&axis.name)
            })
            .map(|axis| (axis.name.clone(), axis.dtype))
            .collect();
        NativeDataset::prediction(frame, &labels, &overrides).map_err(PredictError::InvalidInput)
    }

    /// Returns an axis by fixed-width ID.
    pub fn axis(&self, axis: AxisId) -> Option<&AxisSpec> {
        usize::try_from(axis)
            .ok()
            .and_then(|index| self.axes.get(index))
    }

    /// Resolves a fitted axis name without changing canonical schema order.
    pub fn axis_id(&self, name: &str) -> Option<AxisId> {
        self.axes
            .iter()
            .position(|axis| axis.name == name)
            .and_then(|index| AxisId::try_from(index).ok())
    }

    fn axis_ids(&self) -> Result<HashMap<&str, AxisId>, SaveError> {
        self.axes
            .iter()
            .enumerate()
            .map(|(index, axis)| {
                let axis_id = AxisId::try_from(index).map_err(|_| {
                    SaveError::not_representable("prediction schema has more than u32::MAX axes")
                })?;
                Ok((axis.name.as_str(), axis_id))
            })
            .collect()
    }

    fn validate(&self, options: &LoadOptions) -> Result<(), LoadError> {
        if self.axes.len() > u32::MAX as usize {
            return Err(invalid_artifact(
                "schema.axes",
                "axis count exceeds u32::MAX",
            ));
        }
        let scratch = Self::validation_scratch_bytes_for_axes(&self.axes);
        enforce_allocation_limit(scratch, options)?;
        let mut names = HashSet::new();
        names.try_reserve(self.axes.len()).map_err(|_| {
            invalid_artifact("schema.axes", "unable to allocate axis-name validation set")
        })?;
        for (index, axis) in self.axes.iter().enumerate() {
            if !names.insert(axis.name.as_str()) {
                return Err(invalid_artifact(
                    format!("schema.axes[{index}].name"),
                    format!("duplicate axis name {:?}", axis.name),
                ));
            }
            validate_category_dictionary(&axis.name, &axis.categories, index)?;
            if axis.dtype != LogicalDType::Categorical && !axis.categories.is_empty() {
                return Err(invalid_artifact(
                    format!("schema.axes[{index}].categories"),
                    "non-categorical axis has a category dictionary",
                ));
            }
        }
        Ok(())
    }
}

fn validate_category_dictionary(
    name: &str,
    categories: &[String],
    axis_index: usize,
) -> Result<(), LoadError> {
    if categories.len() > u32::MAX as usize {
        return Err(invalid_artifact(
            format!("schema.axes[{axis_index}].categories"),
            format!("categorical axis {name:?} has more than u32::MAX categories"),
        ));
    }
    let mut unique = HashSet::new();
    unique.try_reserve(categories.len()).map_err(|_| {
        invalid_artifact(
            format!("schema.axes[{axis_index}].categories"),
            "unable to allocate category-label validation set",
        )
    })?;
    for category in categories {
        if !unique.insert(category.as_str()) {
            return Err(invalid_artifact(
                format!("schema.axes[{axis_index}].categories"),
                format!("categorical axis {name:?} contains duplicate label {category:?}"),
            ));
        }
    }
    Ok(())
}

/// Validated owned identity and payload for a future executable rule
/// extension. Wire DTO and bounded decoder types never enter runtime state.
///
/// Current custom [`DynRule`] values are intentionally not converted into this
/// record: typed rule factories arrive in release hardening, so unsupported
/// rules return [`SaveError::NotRepresentable`] instead of producing an opaque,
/// non-runnable model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactRuleExtension {
    key: ExtensionKey,
    payload: Box<[u8]>,
}

impl CompactRuleExtension {
    #[allow(dead_code)] // Used by typed rule factories added during release hardening.
    pub(crate) fn new(key: ExtensionKey, payload: Vec<u8>) -> Result<Self, String> {
        if key.kind() != ExtensionKind::Rule {
            return Err(format!(
                "compact rule extension key has kind {}, expected rule",
                key.kind()
            ));
        }
        Ok(Self {
            key,
            payload: payload.into_boxed_slice(),
        })
    }

    /// Stable validated extension identity.
    pub fn key(&self) -> &ExtensionKey {
        &self.key
    }

    /// Owned opaque extension payload.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

/// Owned left-child membership decision for every built-in rule family.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactRule {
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
        /// Sorted category IDs accepted by the left child.
        accepted: Box<[u32]>,
        /// Complete fitted category domain in its original order.
        domain: Box<[u32]>,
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
    Extension(CompactRuleExtension),
}

impl CompactRule {
    /// Converts one of the four currently supported concrete rule types.
    /// Unknown custom rules are rejected until typed extension factories can
    /// construct an executable runtime rule.
    pub fn try_from_dyn_rule(rule: &dyn DynRule) -> Result<Self, SaveError> {
        if let Some(rule) = rule.as_any().downcast_ref::<ContinuousInterval>() {
            return Ok(Self::Continuous {
                low: rule.low,
                high: rule.high,
                lower_closed: rule.lower_closed,
                upper_closed: rule.upper_closed,
                domain_low: rule.domain.0,
                domain_high: rule.domain.1,
                accept_none: rule.accept_none,
            });
        }
        if let Some(rule) = rule.as_any().downcast_ref::<BelongsTo>() {
            let mut accepted = rule
                .values
                .iter()
                .copied()
                .map(|value| {
                    u32::try_from(value).map_err(|_| {
                        SaveError::not_representable(format!(
                            "categorical rule ID {value} exceeds u32::MAX"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            accepted.sort_unstable();
            let domain = rule
                .domain
                .iter()
                .copied()
                .map(|value| {
                    u32::try_from(value).map_err(|_| {
                        SaveError::not_representable(format!(
                            "categorical domain ID {value} exceeds u32::MAX"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(Self::Categorical {
                accepted: accepted.into_boxed_slice(),
                domain: domain.into_boxed_slice(),
                accept_none: rule.accept_none,
            });
        }
        if let Some(rule) = rule.as_any().downcast_ref::<IntegerInterval>() {
            return Ok(Self::Integer {
                low: rule.low,
                high: rule.high,
                domain_low: rule.domain.0,
                domain_high: rule.domain.1,
                accept_none: rule.accept_none,
            });
        }
        if let Some(rule) = rule.as_any().downcast_ref::<QuantizedContinuousInterval>() {
            return Ok(Self::QuantizedContinuous {
                low_index: rule.low_idx,
                high_index: rule.high_idx,
                lower_closed: rule.lower_closed,
                upper_closed: rule.upper_closed,
                resolution: rule.resolution,
                domain_low_index: rule.domain.0,
                domain_high_index: rule.domain.1,
                accept_none: rule.accept_none,
            });
        }

        Err(SaveError::not_representable(format!(
            "custom split rule {rule:?} has no registered typed artifact extension"
        )))
    }

    /// Geometric/counting volume with the same formulas as the concrete rule.
    pub fn volume(&self) -> Result<f64, LoadError> {
        match self {
            Self::Continuous { low, high, .. } => Ok((high - low).abs()),
            Self::Categorical { accepted, .. } => Ok(accepted.len() as f64),
            Self::Integer { low, high, .. } => Ok(IntegerInterval::discrete_volume(*low, *high)),
            Self::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                ..
            } => Ok(QuantizedContinuousInterval::discrete_volume(
                *low_index,
                *high_index,
                *lower_closed,
                *upper_closed,
            ) * resolution),
            Self::Extension(extension) => Err(LoadError::MissingExtension {
                namespace: extension.key().namespace().to_string(),
                kind: ExtensionKind::Rule,
                version: extension.key().version(),
            }),
        }
    }

    /// Fallibly clones runtime rule state used by bounded validation scratch.
    pub(crate) fn try_clone_runtime(&self, path: &str) -> Result<Self, LoadError> {
        match self {
            Self::Continuous {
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
            Self::Categorical {
                accepted,
                domain,
                accept_none,
            } => {
                let mut accepted_copy = Vec::new();
                accepted_copy
                    .try_reserve_exact(accepted.len())
                    .map_err(|_| {
                        invalid_artifact(path, "unable to allocate categorical accepted IDs")
                    })?;
                accepted_copy.extend_from_slice(accepted);
                let mut domain_copy = Vec::new();
                domain_copy.try_reserve_exact(domain.len()).map_err(|_| {
                    invalid_artifact(path, "unable to allocate categorical domain IDs")
                })?;
                domain_copy.extend_from_slice(domain);
                Ok(Self::Categorical {
                    accepted: accepted_copy.into_boxed_slice(),
                    domain: domain_copy.into_boxed_slice(),
                    accept_none: *accept_none,
                })
            }
            Self::Integer {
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
            Self::QuantizedContinuous {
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
            Self::Extension(extension) => Err(LoadError::MissingExtension {
                namespace: extension.key().namespace().to_string(),
                kind: ExtensionKind::Rule,
                version: extension.key().version(),
            }),
        }
    }

    /// Evaluates this compact membership rule for inspection and diagnostics.
    ///
    /// `None` follows the fitted rule's `accept_none` decision. Extension
    /// rules without an installed runtime implementation return a typed error.
    pub fn contains(&self, value: Option<&DynValue>) -> Result<bool, PredictError> {
        let contains = match self {
            Self::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                domain_low,
                domain_high,
                accept_none,
            } => {
                let rule = ContinuousInterval {
                    low: *low,
                    high: *high,
                    lower_closed: *lower_closed,
                    upper_closed: *upper_closed,
                    domain: (*domain_low, *domain_high),
                    accept_none: *accept_none,
                };
                match value {
                    None => *accept_none,
                    Some(DynValue::Continuous(value)) => {
                        <ContinuousInterval as Rule<f64>>::_evaluate(&rule, &Some(*value))
                    }
                    Some(_) => false,
                }
            }
            Self::Categorical {
                accepted,
                domain,
                accept_none,
            } => match value {
                None => *accept_none,
                Some(DynValue::Categorical(value)) => match u32::try_from(*value) {
                    Ok(value) => !domain.contains(&value) || accepted.contains(&value),
                    Err(_) => true,
                },
                Some(_) => false,
            },
            Self::Integer {
                low,
                high,
                domain_low,
                domain_high,
                accept_none,
            } => {
                let rule = IntegerInterval {
                    low: *low,
                    high: *high,
                    domain: (*domain_low, *domain_high),
                    accept_none: *accept_none,
                };
                match value {
                    None => *accept_none,
                    Some(DynValue::Integer(value)) => {
                        <IntegerInterval as Rule<i64>>::_evaluate(&rule, &Some(*value))
                    }
                    Some(_) => false,
                }
            }
            Self::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none,
            } => {
                let rule = QuantizedContinuousInterval {
                    low_idx: *low_index,
                    high_idx: *high_index,
                    lower_closed: *lower_closed,
                    upper_closed: *upper_closed,
                    resolution: *resolution,
                    domain: (*domain_low_index, *domain_high_index),
                    accept_none: *accept_none,
                };
                match value {
                    None => *accept_none,
                    Some(DynValue::Continuous(value)) => {
                        <QuantizedContinuousInterval as Rule<f64>>::_evaluate(&rule, &Some(*value))
                    }
                    Some(_) => false,
                }
            }
            Self::Extension(extension) => {
                return Err(PredictError::InvalidInput(format!(
                    "compact rule extension {} (version {}) has no executable runtime factory",
                    extension.key().namespace(),
                    extension.key().version()
                )));
            }
        };
        Ok(contains)
    }

    /// Rebuilds the existing rule object used by public distribution APIs.
    /// Prediction callers can precompute these once per call and clone the
    /// resulting conditioned cells without retaining duplicate fitted state.
    pub(crate) fn to_dyn_rule(
        &self,
        axis: &AxisSpec,
        path: &str,
    ) -> Result<Box<dyn DynRule>, LoadError> {
        self.validate_for_axis(axis, path)?;
        match self {
            Self::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(Box::new(ContinuousInterval {
                low: *low,
                high: *high,
                lower_closed: *lower_closed,
                upper_closed: *upper_closed,
                domain: (*domain_low, *domain_high),
                accept_none: *accept_none,
            })),
            Self::Categorical {
                accepted,
                domain,
                accept_none,
            } => {
                let accepted = accepted
                    .iter()
                    .copied()
                    .map(|id| {
                        usize::try_from(id).map_err(|_| {
                            invalid_artifact(path, format!("category ID {id} cannot be indexed"))
                        })
                    })
                    .collect::<Result<HashSet<_>, _>>()?;
                let domain = domain
                    .iter()
                    .copied()
                    .map(|id| {
                        usize::try_from(id).map_err(|_| {
                            invalid_artifact(path, format!("category ID {id} cannot be indexed"))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let domain_names = domain
                    .iter()
                    .map(|id| {
                        axis.categories.get(*id).cloned().ok_or_else(|| {
                            invalid_artifact(
                                path,
                                format!("category ID {id} is outside the label dictionary"),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Box::new(BelongsTo::new(
                    accepted,
                    Arc::new(domain),
                    Arc::new(domain_names),
                    *accept_none,
                )))
            }
            Self::Integer {
                low,
                high,
                domain_low,
                domain_high,
                accept_none,
            } => Ok(Box::new(IntegerInterval {
                low: *low,
                high: *high,
                domain: (*domain_low, *domain_high),
                accept_none: *accept_none,
            })),
            Self::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                domain_low_index,
                domain_high_index,
                accept_none,
            } => Ok(Box::new(QuantizedContinuousInterval {
                low_idx: *low_index,
                high_idx: *high_index,
                lower_closed: *lower_closed,
                upper_closed: *upper_closed,
                resolution: *resolution,
                domain: (*domain_low_index, *domain_high_index),
                accept_none: *accept_none,
            })),
            Self::Extension(extension) => Err(LoadError::MissingExtension {
                namespace: extension.key().namespace().to_string(),
                kind: ExtensionKind::Rule,
                version: extension.key().version(),
            }),
        }
    }

    pub(crate) fn validate_for_axis(&self, axis: &AxisSpec, path: &str) -> Result<(), LoadError> {
        match (self, axis.dtype) {
            (
                Self::Continuous {
                    low,
                    high,
                    domain_low,
                    domain_high,
                    ..
                },
                LogicalDType::Continuous,
            ) => {
                if low.is_nan()
                    || high.is_nan()
                    || domain_low.is_nan()
                    || domain_high.is_nan()
                    || low > high
                    || domain_low > low
                    || high > domain_high
                {
                    return Err(invalid_artifact(path, "invalid continuous interval bounds"));
                }
            }
            (
                Self::Categorical {
                    accepted, domain, ..
                },
                LogicalDType::Categorical,
            ) => {
                if !accepted.windows(2).all(|ids| ids[0] < ids[1]) {
                    return Err(invalid_artifact(
                        path,
                        "accepted category IDs must be strictly sorted",
                    ));
                }
                if !domain.windows(2).all(|ids| ids[0] < ids[1]) {
                    return Err(invalid_artifact(
                        path,
                        "category domain IDs must be unique and strictly sorted",
                    ));
                }
                let category_count = u32::try_from(axis.categories.len())
                    .map_err(|_| invalid_artifact(path, "category dictionary exceeds u32::MAX"))?;
                if domain.iter().any(|id| *id >= category_count)
                    || accepted.iter().any(|id| *id >= category_count)
                {
                    return Err(invalid_artifact(
                        path,
                        "categorical rule references an ID outside the axis dictionary",
                    ));
                }
                if accepted.iter().any(|id| domain.binary_search(id).is_err()) {
                    return Err(invalid_artifact(
                        path,
                        "accepted category IDs must belong to the rule domain",
                    ));
                }
            }
            (
                Self::Integer {
                    low,
                    high,
                    domain_low,
                    domain_high,
                    ..
                },
                LogicalDType::Integer,
            ) => {
                if low > high || domain_low > low || high > domain_high {
                    return Err(invalid_artifact(path, "invalid integer interval bounds"));
                }
            }
            (
                Self::QuantizedContinuous {
                    low_index,
                    high_index,
                    resolution,
                    domain_low_index,
                    domain_high_index,
                    ..
                },
                LogicalDType::QuantizedContinuous(spec),
            ) => {
                if low_index > high_index
                    || domain_low_index > low_index
                    || high_index > domain_high_index
                    || !resolution.is_finite()
                    || *resolution <= 0.0
                    || resolution.to_bits() != spec.resolution().to_bits()
                {
                    return Err(invalid_artifact(
                        path,
                        "invalid quantized-continuous rule or resolution mismatch",
                    ));
                }
            }
            (Self::Extension(extension), _) => {
                return Err(LoadError::MissingExtension {
                    namespace: extension.key().namespace().to_string(),
                    kind: ExtensionKind::Rule,
                    version: extension.key().version(),
                });
            }
            _ => {
                return Err(invalid_artifact(
                    path,
                    format!("rule kind does not match axis dtype {:?}", axis.dtype),
                ));
            }
        }
        Ok(())
    }
}

/// Compact target-axis constraints for a model-specific leaf payload.
#[derive(Debug, Clone, PartialEq)]
pub struct OutcomeRegion {
    rules: Box<[(AxisId, CompactRule)]>,
}

impl OutcomeRegion {
    /// Rebuilds a decoded target region after checking canonical target-axis
    /// order, uniqueness, bounds, and rule/dtype compatibility.
    pub fn try_from_parts(
        rules: Vec<(AxisId, CompactRule)>,
        schema: &PredictionSchema,
    ) -> Result<Self, LoadError> {
        let region = Self {
            rules: rules.into_boxed_slice(),
        };
        region.validate(schema)?;
        Ok(region)
    }

    /// Projects a fitted cell onto target axes in fitted schema order.
    pub fn try_from_cell(cell: &Cell, schema: &PredictionSchema) -> Result<Self, SaveError> {
        let mut rules = Vec::new();
        for (index, axis) in schema.axes.iter().enumerate() {
            if axis.role != AxisRole::Target {
                continue;
            }
            if let Some(rule) = cell.get_rule(&axis.name) {
                let compact_rule = CompactRule::try_from_dyn_rule(rule)?;
                compact_rule
                    .validate_for_axis(axis, &format!("outcome_region.axis[{index}]"))
                    .map_err(SaveError::not_representable)?;
                rules.push((
                    AxisId::try_from(index).map_err(SaveError::not_representable)?,
                    compact_rule,
                ));
            }
        }
        Self::try_from_parts(rules, schema).map_err(SaveError::not_representable)
    }

    /// Target-axis rules in fitted schema order.
    pub fn rules(&self) -> &[(AxisId, CompactRule)] {
        &self.rules
    }

    /// Product of target-rule volumes, including the empty-product convention.
    pub fn target_volume(&self) -> Result<f64, LoadError> {
        self.rules
            .iter()
            .try_fold(1.0, |volume, (_, rule)| Ok(volume * rule.volume()?))
    }

    /// Revalidates a stored region against the schema that will execute it.
    pub fn validate(&self, schema: &PredictionSchema) -> Result<(), LoadError> {
        let expected_axes = schema
            .axes()
            .iter()
            .enumerate()
            .filter(|(_, axis)| axis.role == AxisRole::Target);
        let expected_count = expected_axes.clone().count();
        if self.rules.len() != expected_count {
            return Err(invalid_artifact(
                "outcome_region.rules",
                format!(
                    "target rule count {} does not match schema target count {expected_count}",
                    self.rules.len()
                ),
            ));
        }
        for (index, ((axis_id, rule), (expected_id, axis))) in
            self.rules.iter().zip(expected_axes).enumerate()
        {
            if usize::try_from(*axis_id).ok() != Some(expected_id) {
                return Err(invalid_artifact(
                    format!("outcome_region.rules[{index}].axis"),
                    format!(
                        "target axis ID {axis_id} does not match canonical schema position {expected_id}"
                    ),
                ));
            }
            rule.validate_for_axis(axis, &format!("outcome_region.rules[{index}].rule"))?;
        }
        Ok(())
    }

    pub(crate) fn target_rules(
        &self,
        schema: &PredictionSchema,
    ) -> Result<HashMap<String, Box<dyn DynRule>>, LoadError> {
        self.validate(schema)?;
        self.rules
            .iter()
            .enumerate()
            .map(|(index, (axis_id, rule))| {
                let axis = schema.axis(*axis_id).ok_or_else(|| {
                    invalid_artifact(
                        format!("outcome_region.rules[{index}].axis"),
                        format!("axis ID {axis_id} is out of bounds"),
                    )
                })?;
                Ok((
                    axis.name.clone(),
                    rule.to_dyn_rule(axis, &format!("outcome_region.rules[{index}].rule"))?,
                ))
            })
            .collect()
    }
}

/// Split-centric compact arena node.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactNode {
    Split {
        axis: AxisId,
        rule: CompactRule,
        left: NodeId,
        right: NodeId,
    },
    Leaf {
        payload: LeafId,
    },
}

/// Validated split topology plus dense model-specific leaf payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactTree<L> {
    nodes: Box<[CompactNode]>,
    leaf_payloads: Box<[L]>,
}

impl<L> CompactTree<L> {
    pub(crate) fn validation_scratch_bytes_for_parts(
        schema: &PredictionSchema,
        node_count: usize,
        leaf_count: usize,
    ) -> Result<u64, LoadError> {
        let stack_capacity = node_count.checked_mul(2).ok_or_else(|| {
            invalid_artifact("tree.topology", "validation stack capacity overflow")
        })?;
        Ok(
            PredictionSchema::validation_scratch_bytes_for_axes(schema.axes())
                .saturating_add(allocation_bytes::<u32>(node_count))
                .saturating_add(allocation_bytes::<u32>(leaf_count))
                .saturating_add(allocation_bytes::<u8>(node_count))
                .saturating_add(allocation_bytes::<(usize, bool)>(stack_capacity)),
        )
    }

    /// Checked construction boundary used by artifact migrations and typed
    /// integrations. All topology, schema, reference, and caller node-limit
    /// checks run before the value is returned.
    pub fn try_from_parts(
        nodes: Vec<CompactNode>,
        leaf_payloads: Vec<L>,
        schema: &PredictionSchema,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        if nodes.len() > u32::MAX as usize {
            return Err(invalid_artifact(
                "tree.nodes",
                "node count exceeds u32::MAX",
            ));
        }
        if leaf_payloads.len() > u32::MAX as usize {
            return Err(invalid_artifact(
                "tree.leaf_payloads",
                "leaf payload count exceeds u32::MAX",
            ));
        }
        let tree = Self {
            nodes: nodes.into_boxed_slice(),
            leaf_payloads: leaf_payloads.into_boxed_slice(),
        };
        tree.validate(schema, options)?;
        Ok(tree)
    }

    /// Converts a builder tree without renumbering its arena. Leaf IDs are
    /// dense payload indices only; externally visible leaf node IDs remain the
    /// original `Tree::nodes` indices.
    pub fn try_from_tree<F>(
        tree: &Tree,
        schema: &PredictionSchema,
        mut extract_leaf: F,
    ) -> Result<Self, SaveError>
    where
        F: FnMut(usize, &FittedNode) -> Result<L, SaveError>,
    {
        validate_builder_tree(tree)?;
        let axis_ids = schema.axis_ids()?;
        let mut nodes = Vec::with_capacity(tree.nodes.len());
        let mut leaf_payloads = Vec::with_capacity(tree.leaves.len());

        for (node_id, node) in tree.nodes.iter().enumerate() {
            if node.is_leaf {
                let payload = LeafId::try_from(leaf_payloads.len()).map_err(|_| {
                    SaveError::not_representable("tree has more than u32::MAX leaf payloads")
                })?;
                leaf_payloads.push(extract_leaf(node_id, node)?);
                nodes.push(CompactNode::Leaf { payload });
                continue;
            }

            let split_col = node.split_col.as_deref().ok_or_else(|| {
                SaveError::not_representable(format!("internal node {node_id} has no split column"))
            })?;
            let axis = axis_ids.get(split_col).copied().ok_or_else(|| {
                SaveError::not_representable(format!(
                    "internal node {node_id} references axis {split_col:?} outside the prediction schema"
                ))
            })?;
            let left_index = node.left_child.ok_or_else(|| {
                SaveError::not_representable(format!("internal node {node_id} has no left child"))
            })?;
            let left_node = tree.nodes.get(left_index).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "internal node {node_id} has out-of-bounds left child {left_index}"
                ))
            })?;
            let left_rule = left_node.cell.get_rule(split_col).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "left child {left_index} has no rule for split axis {split_col:?}"
                ))
            })?;
            let rule = CompactRule::try_from_dyn_rule(left_rule)?;
            let axis_spec = schema.axis(axis).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "internal node {node_id} has out-of-bounds axis ID {axis}"
                ))
            })?;
            rule.validate_for_axis(axis_spec, &format!("tree.nodes[{node_id}].rule"))
                .map_err(SaveError::not_representable)?;
            nodes.push(CompactNode::Split {
                axis,
                rule,
                left: NodeId::try_from(left_index).map_err(SaveError::not_representable)?,
                right: NodeId::try_from(node.right_child.ok_or_else(|| {
                    SaveError::not_representable(format!(
                        "internal node {node_id} has no right child"
                    ))
                })?)
                .map_err(SaveError::not_representable)?,
            });
        }

        let mut options = LoadOptions::default();
        options.max_nodes = u32::MAX;
        Self::try_from_parts(nodes, leaf_payloads, schema, &options)
            .map_err(SaveError::not_representable)
    }

    /// Compact arena aligned exactly with the original builder arena.
    pub fn nodes(&self) -> &[CompactNode] {
        &self.nodes
    }

    /// Dense model-specific leaf payloads indexed by [`LeafId`].
    pub fn leaf_payloads(&self) -> &[L] {
        &self.leaf_payloads
    }

    /// Resolves a leaf arena node to its dense payload without exposing an
    /// unchecked `LeafId` conversion to prediction consumers.
    pub fn leaf_payload(&self, node_id: NodeId) -> Option<&L> {
        let node = self.nodes.get(usize::try_from(node_id).ok()?)?;
        let CompactNode::Leaf { payload } = node else {
            return None;
        };
        self.leaf_payloads.get(usize::try_from(*payload).ok()?)
    }

    /// Validates root existence, caller node limit, child/axis/payload bounds,
    /// cycles, unique parents/payloads, and full reachability.
    pub fn validate(
        &self,
        schema: &PredictionSchema,
        options: &LoadOptions,
    ) -> Result<(), LoadError> {
        schema.validate(options)?;
        let actual_nodes = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        if actual_nodes > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: actual_nodes,
            });
        }
        let actual_payloads = u64::try_from(self.leaf_payloads.len()).unwrap_or(u64::MAX);
        if actual_payloads > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: actual_payloads,
            });
        }
        if self.leaf_payloads.len() > self.nodes.len() {
            return Err(invalid_artifact(
                "tree.leaf_payloads",
                format!(
                    "payload count {} exceeds node count {}",
                    self.leaf_payloads.len(),
                    self.nodes.len()
                ),
            ));
        }
        if self.nodes.is_empty() {
            return Err(invalid_artifact(
                "tree.root",
                "compact tree has no root node",
            ));
        }

        let stack_capacity = self.nodes.len().checked_mul(2).ok_or_else(|| {
            invalid_artifact("tree.topology", "validation stack capacity overflow")
        })?;
        let validation_scratch = Self::validation_scratch_bytes_for_parts(
            schema,
            self.nodes.len(),
            self.leaf_payloads.len(),
        )?;
        enforce_allocation_limit(validation_scratch, options)?;

        let mut incoming = try_filled_scratch(self.nodes.len(), 0_u32, "tree.topology")?;
        let mut payload_uses =
            try_filled_scratch(self.leaf_payloads.len(), 0_u32, "tree.leaf_payloads")?;
        for (index, node) in self.nodes.iter().enumerate() {
            match node {
                CompactNode::Split {
                    axis,
                    rule,
                    left,
                    right,
                } => {
                    let axis_spec = schema.axis(*axis).ok_or_else(|| {
                        invalid_artifact(
                            format!("tree.nodes[{index}].axis"),
                            format!("axis ID {axis} is out of bounds"),
                        )
                    })?;
                    rule.validate_for_axis(axis_spec, &format!("tree.nodes[{index}].rule"))?;
                    for (side, child) in [("left", left), ("right", right)] {
                        let child_index = usize::try_from(*child).map_err(|_| {
                            invalid_artifact(
                                format!("tree.nodes[{index}].{side}"),
                                format!("child ID {child} cannot be indexed"),
                            )
                        })?;
                        let incoming_count = incoming.get_mut(child_index).ok_or_else(|| {
                            invalid_artifact(
                                format!("tree.nodes[{index}].{side}"),
                                format!("child ID {child} is out of bounds"),
                            )
                        })?;
                        *incoming_count = incoming_count.checked_add(1).ok_or_else(|| {
                            invalid_artifact("tree.topology", "incoming edge count overflow")
                        })?;
                    }
                }
                CompactNode::Leaf { payload } => {
                    let payload_index = usize::try_from(*payload).map_err(|_| {
                        invalid_artifact(
                            format!("tree.nodes[{index}].payload"),
                            format!("payload ID {payload} cannot be indexed"),
                        )
                    })?;
                    let uses = payload_uses.get_mut(payload_index).ok_or_else(|| {
                        invalid_artifact(
                            format!("tree.nodes[{index}].payload"),
                            format!("payload ID {payload} is out of bounds"),
                        )
                    })?;
                    *uses = uses.checked_add(1).ok_or_else(|| {
                        invalid_artifact("tree.leaf_payloads", "payload use count overflow")
                    })?;
                }
            }
        }

        if incoming[0] != 0 {
            return Err(invalid_artifact(
                "tree.root",
                "root node must not have an incoming edge",
            ));
        }
        for (index, count) in incoming.iter().enumerate().skip(1) {
            if *count != 1 {
                return Err(invalid_artifact(
                    format!("tree.nodes[{index}]"),
                    format!("node must have exactly one parent, found {count}"),
                ));
            }
        }
        for (payload, count) in payload_uses.iter().enumerate() {
            if *count != 1 {
                return Err(invalid_artifact(
                    format!("tree.leaf_payloads[{payload}]"),
                    format!("payload must be referenced exactly once, found {count}"),
                ));
            }
        }

        let mut colors = try_filled_scratch(self.nodes.len(), 0_u8, "tree.topology")?;
        let mut stack = Vec::new();
        stack.try_reserve_exact(stack_capacity).map_err(|_| {
            invalid_artifact(
                "tree.topology",
                "unable to allocate bounded topology validation stack",
            )
        })?;
        stack.push((0_usize, false));
        while let Some((index, exiting)) = stack.pop() {
            if exiting {
                colors[index] = 2;
                continue;
            }
            match colors[index] {
                1 => {
                    return Err(invalid_artifact(
                        format!("tree.nodes[{index}]"),
                        "cycle detected",
                    ));
                }
                2 => continue,
                _ => {}
            }
            colors[index] = 1;
            stack.push((index, true));
            if let CompactNode::Split { left, right, .. } = &self.nodes[index] {
                let right = usize::try_from(*right).map_err(|_| {
                    invalid_artifact(
                        format!("tree.nodes[{index}].right"),
                        "right child ID cannot be indexed",
                    )
                })?;
                let left = usize::try_from(*left).map_err(|_| {
                    invalid_artifact(
                        format!("tree.nodes[{index}].left"),
                        "left child ID cannot be indexed",
                    )
                })?;
                stack.push((right, false));
                stack.push((left, false));
            }
        }
        if let Some(index) = colors.iter().position(|color| *color != 2) {
            return Err(invalid_artifact(
                format!("tree.nodes[{index}]"),
                "node is unreachable from root",
            ));
        }

        Ok(())
    }

    /// Leaves reachable from each row using feature columns only. Missing
    /// split columns fan out into both branches, matching [`Tree`].
    pub fn predict_leaves_x(
        &self,
        schema: &PredictionSchema,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        self.leaves_with(schema, dataset, &dataset.feature_columns())
    }

    /// Leaves reachable from each row using all supplied feature and target
    /// columns. Nulls route through the compact rule's `accept_none` value.
    pub fn predict_leaves_xy(
        &self,
        schema: &PredictionSchema,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        self.leaves_with(schema, dataset, &dataset.columns())
    }

    fn leaves_with(
        &self,
        schema: &PredictionSchema,
        dataset: &dyn DatasetView,
        columns: &[&dyn ColumnView],
    ) -> Result<Vec<Vec<usize>>, PredictError> {
        let columns: HashMap<&str, &dyn ColumnView> = columns
            .iter()
            .map(|column| (column.name(), *column))
            .collect();
        (0..dataset.n_rows())
            .map(|row| self.walk_leaves(schema, row, &columns))
            .collect()
    }

    fn walk_leaves(
        &self,
        schema: &PredictionSchema,
        row: usize,
        columns: &HashMap<&str, &dyn ColumnView>,
    ) -> Result<Vec<usize>, PredictError> {
        if self.nodes.is_empty() {
            return Err(invalid_prediction("compact tree has no root node"));
        }
        let mut leaves = Vec::new();
        let mut stack = vec![0_u32];
        let mut visited = 0_usize;

        while let Some(node_id) = stack.pop() {
            visited = visited
                .checked_add(1)
                .ok_or_else(|| invalid_prediction("compact tree traversal visit count overflow"))?;
            if visited > self.nodes.len() {
                return Err(invalid_prediction(
                    "compact tree traversal encountered a cycle or shared child",
                ));
            }
            let node_index = usize::try_from(node_id)
                .map_err(|_| invalid_prediction(format!("node ID {node_id} cannot be indexed")))?;
            let node = self
                .nodes
                .get(node_index)
                .ok_or_else(|| invalid_prediction(format!("node ID {node_id} is out of bounds")))?;
            match node {
                CompactNode::Leaf { payload } => {
                    let payload_index = usize::try_from(*payload).map_err(|_| {
                        invalid_prediction(format!("payload ID {payload} cannot be indexed"))
                    })?;
                    if self.leaf_payloads.get(payload_index).is_none() {
                        return Err(invalid_prediction(format!(
                            "payload ID {payload} is out of bounds"
                        )));
                    }
                    leaves.push(node_index);
                }
                CompactNode::Split {
                    axis,
                    rule,
                    left,
                    right,
                } => {
                    let axis = schema.axis(*axis).ok_or_else(|| {
                        invalid_prediction(format!("axis ID {axis} is out of bounds"))
                    })?;
                    match columns.get(axis.name.as_str()) {
                        Some(column) => {
                            let value = column.get_dyn_value(row);
                            stack.push(if rule.contains(value.as_ref())? {
                                *left
                            } else {
                                *right
                            });
                        }
                        None => {
                            stack.push(*right);
                            stack.push(*left);
                        }
                    }
                }
            }
        }
        Ok(leaves)
    }
}

fn validate_builder_tree(tree: &Tree) -> Result<(), SaveError> {
    if tree.nodes.is_empty() {
        return Err(SaveError::not_representable(
            "builder tree has no root node",
        ));
    }
    if tree.nodes.len() > u32::MAX as usize {
        return Err(SaveError::not_representable(
            "builder tree has more than u32::MAX nodes",
        ));
    }
    if tree.nodes[0].parent.is_some() {
        return Err(SaveError::not_representable(
            "builder tree root has a parent",
        ));
    }

    let mut incoming = vec![0_u32; tree.nodes.len()];
    let mut actual_leaves = Vec::new();
    for (index, node) in tree.nodes.iter().enumerate() {
        if node.is_leaf {
            if node.left_child.is_some() || node.right_child.is_some() || node.split_col.is_some() {
                return Err(SaveError::not_representable(format!(
                    "builder leaf node {index} contains split topology"
                )));
            }
            actual_leaves.push(index);
            continue;
        }
        let left = node.left_child.ok_or_else(|| {
            SaveError::not_representable(format!("internal node {index} has no left child"))
        })?;
        let right = node.right_child.ok_or_else(|| {
            SaveError::not_representable(format!("internal node {index} has no right child"))
        })?;
        if node.split_col.is_none() {
            return Err(SaveError::not_representable(format!(
                "internal node {index} has no split column"
            )));
        }
        for child in [left, right] {
            let count = incoming.get_mut(child).ok_or_else(|| {
                SaveError::not_representable(format!(
                    "internal node {index} has out-of-bounds child {child}"
                ))
            })?;
            *count = count.checked_add(1).ok_or_else(|| {
                SaveError::not_representable("builder tree incoming edge count overflow")
            })?;
            if tree.nodes[child].parent != Some(index) {
                return Err(SaveError::not_representable(format!(
                    "child {child} does not name internal node {index} as parent"
                )));
            }
        }
    }
    if incoming[0] != 0 {
        return Err(SaveError::not_representable(
            "builder tree root has an incoming edge",
        ));
    }
    if let Some((index, count)) = incoming
        .iter()
        .copied()
        .enumerate()
        .skip(1)
        .find(|(_, count)| *count != 1)
    {
        return Err(SaveError::not_representable(format!(
            "builder node {index} has {count} parents"
        )));
    }

    let mut cached_leaves = tree.leaves.clone();
    cached_leaves.sort_unstable();
    if cached_leaves.windows(2).any(|pair| pair[0] == pair[1]) || cached_leaves != actual_leaves {
        return Err(SaveError::not_representable(
            "builder tree leaf cache does not match arena leaves",
        ));
    }

    let mut colors = vec![0_u8; tree.nodes.len()];
    let mut stack = vec![(0_usize, false)];
    while let Some((index, exiting)) = stack.pop() {
        if exiting {
            colors[index] = 2;
            continue;
        }
        if colors[index] == 1 {
            return Err(SaveError::not_representable(format!(
                "builder tree contains a cycle at node {index}"
            )));
        }
        if colors[index] == 2 {
            continue;
        }
        colors[index] = 1;
        stack.push((index, true));
        if !tree.nodes[index].is_leaf {
            let right = tree.nodes[index].right_child.ok_or_else(|| {
                SaveError::not_representable(format!("internal node {index} has no right child"))
            })?;
            let left = tree.nodes[index].left_child.ok_or_else(|| {
                SaveError::not_representable(format!("internal node {index} has no left child"))
            })?;
            stack.push((right, false));
            stack.push((left, false));
        }
    }
    if let Some(index) = colors.iter().position(|color| *color != 2) {
        return Err(SaveError::not_representable(format!(
            "builder node {index} is unreachable from root"
        )));
    }
    Ok(())
}

fn invalid_artifact(path: impl Into<String>, reason: impl Into<String>) -> LoadError {
    LoadError::InvalidArtifact {
        path: path.into(),
        reason: reason.into(),
    }
}

fn try_filled_scratch<T: Clone>(
    len: usize,
    value: T,
    path: &'static str,
) -> Result<Vec<T>, LoadError> {
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(len).map_err(|_| {
        invalid_artifact(
            path,
            format!("unable to allocate validation scratch for {len} items"),
        )
    })?;
    scratch.resize(len, value);
    Ok(scratch)
}

fn allocation_bytes<T>(len: usize) -> u64 {
    u64::try_from(len)
        .unwrap_or(u64::MAX)
        .checked_mul(u64::try_from(std::mem::size_of::<T>()).unwrap_or(u64::MAX))
        .unwrap_or(u64::MAX)
}

fn validation_set_bytes(len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    // `HashSet<&str>` uses an implementation-private bucket/control layout.
    // Eight words per requested entry plus a small-table allowance exceeds
    // the current key, hash/control, load-factor, and alignment footprint on
    // supported pointer widths without depending on persisted hash order.
    128_u64.saturating_add(allocation_bytes::<[usize; 8]>(len))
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

fn invalid_prediction(reason: impl Into<String>) -> PredictError {
    PredictError::InvalidInput(reason.into())
}
