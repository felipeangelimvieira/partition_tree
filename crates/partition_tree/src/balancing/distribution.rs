//! Conditional laws against the fitted weighted empirical target marginal.
use std::collections::HashMap;
use std::sync::Arc;

use crate::PTFrame;
use crate::api::PredictError;
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Schema};
use rayon::prelude::*;

use super::TargetReference;
use super::reference::{canonicalize, compare_atoms};
use crate::conf::original_target_name;
use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use crate::estimators::target_join::align_target_columns;
use crate::parallelism::WorkerBudget;
use crate::predict::conditional::{ConditionalBatch, is_grid_point};
use crate::predict::{MeanVector, PiecewiseDensityRatioDistribution};
use crate::rule::{DynRule, DynValue};
use crate::rules::{ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

enum EmpiricalQuery {
    Ratio,
    BinMass,
    PointMass,
}

struct AtomProjection {
    source: Arc<TargetReference>,
    groups: Vec<Vec<usize>>,
}

pub(crate) struct EmpiricalDistributions {
    projection: Option<Arc<AtomProjection>>,
    reference: Arc<TargetReference>,
    labels: Arc<HashMap<String, Vec<String>>>,
    laws: Vec<Arc<PiecewiseDensityRatioDistribution>>,
    workers: WorkerBudget,
}

pub(crate) fn fitted_reference(
    reference: Option<&Arc<TargetReference>>,
) -> Result<&Arc<TargetReference>, PredictError> {
    reference.ok_or_else(|| {
        PredictError::InvalidInput(
            "refit the estimator to obtain the empirical target atoms".into(),
        )
    })
}

impl TargetReference {
    /// Align numeric queries to the fitted representation. Off-lattice atoms
    /// have zero point mass, while a numeric CDF threshold can fall between atoms.
    pub(crate) fn query_frame(
        &self,
        y: &PTFrame,
        rows: usize,
        cdf: bool,
    ) -> Result<(PTFrame, Vec<bool>), PredictError> {
        if y.width() != self.columns.len() || y.height() != rows {
            return Err(PredictError::InvalidInput(format!(
                "expected {rows} target rows and {} columns",
                self.columns.len()
            )));
        }
        let targets = self
            .columns
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        let y = align_target_columns(y, &targets)?;
        let mut outside = vec![false; rows];
        let mut fields = Vec::with_capacity(y.width());
        let mut arrays = Vec::with_capacity(y.width());
        for ((name, dtype), (field, array)) in self.columns.iter().zip(
            y.batch()
                .schema_ref()
                .fields()
                .iter()
                .zip(y.batch().columns()),
        ) {
            let physical = field.data_type();
            let array: ArrayRef = match dtype {
                LogicalDType::Integer if physical.is_floating() => {
                    let numbers = arrow_cast::cast(array, &DataType::Float64)
                        .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
                    let numbers = numbers.as_primitive::<Float64Type>();
                    if cdf && numbers.iter().flatten().any(f64::is_nan) {
                        return Err(PredictError::InvalidInput("NaN CDF threshold".into()));
                    }
                    Arc::new(Int64Array::from_iter(numbers.iter().enumerate().map(
                        |(i, v)| {
                            v.map(|v| {
                                outside[i] |= v.is_nan()
                                    || v < i64::MIN as f64
                                    || (!cdf && (v >= -(i64::MIN as f64) || v.fract() != 0.));
                                v.floor() as i64
                            })
                        },
                    )))
                }
                LogicalDType::QuantizedContinuous(spec) if !cdf && physical.is_floating() => {
                    let numbers = arrow_cast::cast(array, &DataType::Float64)
                        .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
                    Arc::new(Float64Array::from_iter(
                        numbers
                            .as_primitive::<Float64Type>()
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                v.map(|v| {
                                    if spec.quantize_value(v).is_err() {
                                        outside[i] = true;
                                        0.0
                                    } else {
                                        v
                                    }
                                })
                            }),
                    ))
                }
                _ => array.clone(),
            };
            let mut field = field
                .as_ref()
                .clone()
                .with_data_type(array.data_type().clone());
            if cdf && let LogicalDType::QuantizedContinuous(spec) = dtype {
                let meta = field.metadata_mut();
                if let Some(declared) = meta.remove("pt.logical_dtype") {
                    let step = meta
                        .remove("pt.resolution")
                        .and_then(|v| v.parse::<f64>().ok());
                    if declared != "quantized_continuous" || step != Some(spec.resolution()) {
                        return Err(PredictError::InvalidInput(format!(
                            "conflicting target declaration for {name}"
                        )));
                    }
                }
            }
            fields.push(field);
            arrays.push(array);
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
        Ok((
            PTFrame::from_batch(batch).map_err(PredictError::InvalidInput)?,
            outside,
        ))
    }

    pub(crate) fn mask_unknown_atoms(
        &self,
        target: &dyn crate::DatasetView,
        unknown: &[bool],
        ratios: &mut [f64],
    ) {
        let columns: Vec<_> = self
            .columns
            .iter()
            .map(|(name, _)| target.column(name).unwrap())
            .collect();
        for (row, ratio) in ratios.iter_mut().enumerate() {
            let atom: Vec<_> = columns
                .iter()
                .map(|column| {
                    let mut v = column.get_dyn_value(row);
                    canonicalize(&mut v, column.logical_dtype());
                    v
                })
                .collect();
            if unknown[row] || self.index(&atom).is_none() {
                *ratio = 0.;
            }
        }
    }
}

/// Map a scalar interval to its contiguous slice of the ordered training atoms.
impl TargetReference {
    fn interval(&self, rule: &dyn DynRule) -> std::ops::Range<usize> {
        use DynValue::*;
        let (low, high, closed_low, closed_high) =
            if let Some(r) = rule.as_any().downcast_ref::<IntegerInterval>() {
                (Integer(r.low), Integer(r.high), true, true)
            } else if let Some(r) = rule.as_any().downcast_ref::<ContinuousInterval>() {
                (
                    Continuous(r.low),
                    Continuous(r.high),
                    r.lower_closed,
                    r.upper_closed,
                )
            } else {
                let r = rule
                    .as_any()
                    .downcast_ref::<QuantizedContinuousInterval>()
                    .expect("ordered target rules are numeric intervals");
                (
                    Continuous(r.low_idx as f64 * r.resolution),
                    Continuous(r.high_idx as f64 * r.resolution),
                    r.lower_closed,
                    r.upper_closed,
                )
            };
        let mut lower = [Some(low)];
        let mut upper = [Some(high)];
        canonicalize(&mut lower[0], LogicalDType::Continuous);
        canonicalize(&mut upper[0], LogicalDType::Continuous);
        let start = self.rows.partition_point(|atom| {
            let cmp = compare_atoms(atom, &lower);
            cmp.is_lt() || (!closed_low && cmp.is_eq())
        });
        let end = self.rows.partition_point(|atom| {
            let cmp = compare_atoms(atom, &upper);
            cmp.is_lt() || (closed_high && cmp.is_eq())
        });
        start..end
    }

    fn prefix_mass(&self) -> &[f64] {
        self.cumulative_weights.get_or_init(|| {
            let mut prefix = Vec::with_capacity(self.weights.len() + 1);
            let mut sum = 0.;
            prefix.push(sum);
            for w in &self.weights {
                sum += w;
                prefix.push(sum);
            }
            prefix
        })
    }
}

fn cumulative_mass(ranges: &[(std::ops::Range<usize>, f64)], prefix: &[f64], end: usize) -> f64 {
    ranges
        .iter()
        .filter(|(range, _)| range.start < end)
        .map(|(range, ratio)| ratio * (prefix[range.end.min(end)] - prefix[range.start]))
        .sum()
}

impl EmpiricalDistributions {
    pub(crate) fn new(
        reference: Arc<TargetReference>,
        labels: &HashMap<String, Vec<String>>,
        laws: Vec<PiecewiseDensityRatioDistribution>,
        workers: WorkerBudget,
    ) -> Self {
        Self {
            projection: None,
            reference,
            labels: Arc::new(labels.clone()),
            laws: laws.into_iter().map(Arc::new).collect(),
            workers,
        }
    }

    fn dataset(&self, y: &PTFrame, cdf: bool) -> Result<NativeDataset, PredictError> {
        let dtypes = self
            .reference
            .columns
            .iter()
            .map(|(name, dtype)| {
                let dtype = if cdf && matches!(dtype, LogicalDType::QuantizedContinuous(_)) {
                    LogicalDType::Continuous
                } else {
                    *dtype
                };
                (name.clone(), dtype)
            })
            .collect();
        NativeDataset::prediction(y, &self.labels, &dtypes).map_err(PredictError::InvalidInput)
    }

    fn source(&self) -> &Arc<TargetReference> {
        self.projection
            .as_ref()
            .map_or(&self.reference, |p| &p.source)
    }

    fn full_ratio(&self, law: &PiecewiseDensityRatioDistribution, index: usize) -> f64 {
        let source = self.source();
        let atom = &source.rows[index];
        law.cells()
            .iter()
            .filter(|cell| {
                source
                    .columns
                    .iter()
                    .zip(atom)
                    .all(|((name, _), value)| cell.target_rules[name].contains(value.as_ref()))
            })
            .map(|cell| cell.normalized_ratio())
            .sum()
    }

    fn mass(&self, law: &PiecewiseDensityRatioDistribution, index: usize) -> f64 {
        match &self.projection {
            Some(projection) => projection.groups[index]
                .iter()
                .map(|&i| projection.source.weights[i] * self.full_ratio(law, i))
                .sum(),
            None => self.reference.weights[index] * self.full_ratio(law, index),
        }
    }

    fn evaluate(&self, y: &PTFrame, query: EmpiricalQuery) -> Result<Vec<f64>, PredictError> {
        self.workers.install(PredictError::InvalidInput, || {
            let (y, outside) = self.reference.query_frame(y, self.len(), false)?;
            let dataset = self.dataset(&y, false)?;
            let unknown = unknown_target_categories(&y, &dataset);
            let columns = dataset.columns();
            Ok(self
                .laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if outside[row] || unknown[row] {
                        return 0.;
                    }
                    let mut atom = Vec::with_capacity(columns.len());
                    for column in &columns {
                        let mut value = column.get_dyn_value(row);
                        if matches!(query, EmpiricalQuery::PointMass)
                            && let LogicalDType::QuantizedContinuous(spec) = column.logical_dtype()
                            && !column.get_f64(row).is_some_and(|v| is_grid_point(spec, v))
                        {
                            return 0.;
                        }
                        canonicalize(&mut value, column.logical_dtype());
                        atom.push(value);
                    }
                    self.reference.index(&atom).map_or(0., |i| {
                        if !matches!(query, EmpiricalQuery::Ratio) {
                            self.mass(law, i)
                        } else if self.projection.is_none() {
                            self.full_ratio(law, i)
                        } else {
                            self.mass(law, i) / self.reference.weights[i]
                        }
                    })
                })
                .collect())
        })
    }

    fn intervals(
        &self,
        law: &PiecewiseDensityRatioDistribution,
        name: &str,
    ) -> Vec<(std::ops::Range<usize>, f64)> {
        if self.projection.is_some() {
            return self
                .reference
                .weights
                .iter()
                .enumerate()
                .filter_map(|(i, weight)| {
                    let mass = self.mass(law, i);
                    (mass > 0.).then(|| (i..i + 1, mass / weight))
                })
                .collect();
        }
        law.cells()
            .iter()
            .filter_map(|cell| {
                let range = self.reference.interval(cell.target_rules[name].as_ref());
                (!range.is_empty() && cell.normalized_ratio() > 0.)
                    .then(|| (range, cell.normalized_ratio()))
            })
            .collect()
    }

    fn ordered(&self) -> Result<(&str, LogicalDType), PredictError> {
        match self.reference.columns.as_slice() {
            [(name, dtype)]
                if *dtype != LogicalDType::Categorical
                    && self.reference.rows.first().is_some_and(|r| r[0].is_some()) =>
            {
                Ok((name, *dtype))
            }
            _ => Err(PredictError::InvalidInput(
                "expected one ordered numeric target without missing outcomes".into(),
            )),
        }
    }
}

impl ConditionalBatch for EmpiricalDistributions {
    fn sample(&self, n: usize, rng: &mut rand::rngs::StdRng) -> Result<PTFrame, PredictError> {
        use rand::Rng;
        let columns: Vec<_> = self
            .reference
            .columns
            .iter()
            .map(|(name, dtype)| {
                (
                    name.clone(),
                    *dtype,
                    self.labels.get(name).cloned().unwrap_or_default(),
                )
            })
            .collect();
        let mut draws = Vec::with_capacity(self.len() * n);
        for law in &self.laws {
            let atoms = crate::predict::sampling::sampler(
                (0..self.reference.rows.len()).map(|index| self.mass(law, index)),
            )?;
            for _ in 0..n {
                let index = rng.sample(&atoms);
                draws.push(
                    self.reference.rows[index]
                        .iter()
                        .map(|v| {
                            v.clone().ok_or_else(|| {
                                PredictError::InvalidInput("cannot sample missing outcome".into())
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
        }
        crate::predict::sampling::draw_frame(&columns, draws)
    }

    fn category_code(&self, field: &str, label: &str) -> Result<Option<usize>, PredictError> {
        let (name, dtype) = self
            .reference
            .columns
            .iter()
            .find(|(name, _)| *name == field || original_target_name(name) == field)
            .ok_or_else(|| PredictError::InvalidInput(format!("unknown output '{field}'")))?;
        Ok((*dtype == LogicalDType::Categorical).then(|| {
            self.labels
                .get(name)
                .and_then(|labels| labels.iter().position(|v| v == label))
                .unwrap_or(usize::MAX)
        }))
    }
    fn probability(
        &self,
        events: &[crate::predict::events::Event],
    ) -> Result<Vec<f64>, PredictError> {
        let mut selected = vec![true; self.reference.rows.len()];
        for event in events {
            let index = self
                .reference
                .columns
                .iter()
                .position(|(name, _)| {
                    *name == event.field || original_target_name(name) == event.field
                })
                .ok_or_else(|| {
                    PredictError::InvalidInput(format!("unknown output '{}'", event.field))
                })?;
            for (keep, atom) in selected.iter_mut().zip(&self.reference.rows) {
                *keep &= match &atom[index] {
                    Some(value) => crate::predict::events::matches(value, event)?,
                    None => false,
                };
            }
        }
        Ok(self
            .laws
            .iter()
            .map(|law| {
                selected
                    .iter()
                    .enumerate()
                    .filter(|(_, keep)| **keep)
                    .map(|(index, _)| self.mass(law, index))
                    .sum()
            })
            .collect())
    }

    fn output_names(&self) -> Vec<&str> {
        self.reference
            .columns
            .iter()
            .map(|(name, _)| original_target_name(name))
            .collect()
    }

    fn project(&self, indices: &[usize]) -> Result<crate::ConditionalDistributions, PredictError> {
        let source = self.source();
        let columns: Vec<_> = indices
            .iter()
            .map(|&i| self.reference.columns[i].clone())
            .collect();
        let positions: Vec<_> = columns
            .iter()
            .map(|column| source.columns.iter().position(|c| c == column).unwrap())
            .collect();
        let project = |row: &Vec<Option<DynValue>>| {
            positions
                .iter()
                .map(|&i| row[i].clone())
                .collect::<Vec<_>>()
        };
        let mut reference = TargetReference {
            columns,
            rows: source.rows.iter().map(project).collect(),
            weights: source.weights.clone(),
            cumulative_weights: Default::default(),
        };
        reference.aggregate_atoms();
        let mut groups = vec![Vec::new(); reference.rows.len()];
        for (i, row) in source.rows.iter().enumerate() {
            let atom = reference
                .index(&project(row))
                .ok_or_else(|| PredictError::Numerical("unknown projected atom".into()))?;
            groups[atom].push(i);
        }
        Ok(crate::ConditionalDistributions::from_batch(Self {
            reference: Arc::new(reference),
            projection: Some(Arc::new(AtomProjection {
                source: source.clone(),
                groups,
            })),
            labels: self.labels.clone(),
            laws: self.laws.clone(),
            workers: self.workers.clone(),
        }))
    }

    fn len(&self) -> usize {
        self.laws.len()
    }
    fn take(&self, indices: &[usize]) -> Result<crate::ConditionalDistributions, PredictError> {
        Ok(crate::ConditionalDistributions::from_batch(Self {
            projection: self.projection.clone(),
            reference: self.reference.clone(),
            labels: self.labels.clone(),
            laws: indices.iter().map(|&i| self.laws[i].clone()).collect(),
            workers: self.workers.clone(),
        }))
    }
    fn means(&self) -> Result<Vec<Vec<f64>>, PredictError> {
        let reference = &self.reference;
        if reference.columns.len() == 1 {
            self.ordered()?;
        } else if reference
            .columns
            .iter()
            .any(|(_, dtype)| *dtype == LogicalDType::Categorical)
            || reference.rows.iter().flatten().any(Option::is_none)
        {
            return Err(PredictError::InvalidInput(
                "expected numeric targets without missing outcomes".into(),
            ));
        }
        self.workers.install(PredictError::InvalidInput, || {
            Ok(reference
                .columns
                .iter()
                .enumerate()
                .map(|(index, (name, dtype))| {
                    self.laws
                        .par_iter()
                        .map(|law| {
                            if matches!(dtype, LogicalDType::QuantizedContinuous(_)) {
                                self.reference
                                    .rows
                                    .iter()
                                    .enumerate()
                                    .map(|(i, atom)| {
                                        let Some(DynValue::Continuous(value)) = atom[index] else {
                                            unreachable!()
                                        };
                                        self.mass(law, i) * value
                                    })
                                    .sum()
                            } else {
                                law.cells()
                                    .iter()
                                    .map(|cell| {
                                        cell.normalized_ratio()
                                            * cell.reference.numeric_first_moments[name]
                                    })
                                    .sum()
                            }
                        })
                        .collect()
                })
                .collect())
        })
    }
    fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, EmpiricalQuery::Ratio)
    }
    fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, EmpiricalQuery::PointMass)
    }
    fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, EmpiricalQuery::BinMass)
    }
    fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        let (name, _) = self.ordered()?;
        self.workers.install(PredictError::InvalidInput, || {
            let (y, outside) = self.reference.query_frame(y, self.len(), true)?;
            let dataset = self.dataset(&y, true)?;
            let columns = dataset.columns();
            self.laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if outside[row] {
                        return Ok(0.);
                    }
                    let v = columns[0].get_dyn_value(row).ok_or_else(|| {
                        PredictError::InvalidInput("missing CDF threshold".into())
                    })?;
                    if matches!(v, DynValue::Continuous(x) if x.is_nan()) {
                        return Err(PredictError::InvalidInput("NaN CDF threshold".into()));
                    }
                    let mut threshold = [Some(v)];
                    canonicalize(&mut threshold[0], LogicalDType::Continuous);
                    let end = self
                        .reference
                        .rows
                        .partition_point(|atom| !compare_atoms(atom, &threshold).is_gt());
                    let ranges = self.intervals(law, name);
                    let prefix = self.reference.prefix_mass();
                    let total = cumulative_mass(&ranges, prefix, self.reference.rows.len());
                    Ok(cumulative_mass(&ranges, prefix, end) / total)
                })
                .collect()
        })
    }
    fn quantile(&self, probabilities: &[f64]) -> Result<PTFrame, PredictError> {
        let (name, dtype) = self.ordered()?;
        if probabilities.len() != self.len()
            || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        let indices: Vec<_> = self.workers.install(PredictError::InvalidInput, || {
            Ok(self
                .laws
                .par_iter()
                .zip(probabilities)
                .map(|(law, p)| {
                    let ranges = self.intervals(law, name);
                    let mut low = ranges.iter().map(|(r, _)| r.start).min().unwrap();
                    let mut high = ranges.iter().map(|(r, _)| r.end - 1).max().unwrap();
                    if *p == 0. {
                        return low;
                    }
                    if *p == 1. {
                        return high;
                    }
                    let prefix = self.reference.prefix_mass();
                    // Aggregating duplicate atoms can round the represented total away from one.
                    let threshold = p * cumulative_mass(&ranges, prefix, high + 1);
                    while low < high {
                        let mid = low + (high - low) / 2;
                        if cumulative_mass(&ranges, prefix, mid + 1) < threshold {
                            low = mid + 1;
                        } else {
                            high = mid;
                        }
                    }
                    low
                })
                .collect())
        })?;
        let out: ArrayRef = if dtype == LogicalDType::Integer {
            Arc::new(Int64Array::from_iter_values(indices.into_iter().map(|i| {
                match self.reference.rows[i][0] {
                    Some(DynValue::Integer(x)) => x,
                    _ => unreachable!(),
                }
            })))
        } else {
            Arc::new(Float64Array::from_iter_values(indices.into_iter().map(
                |i| match self.reference.rows[i][0] {
                    Some(DynValue::Continuous(x)) => x,
                    _ => unreachable!(),
                },
            )))
        };
        PTFrame::from_columns([(original_target_name(name), out)])
            .map_err(PredictError::InvalidInput)
    }
}

pub(crate) fn point_predictions(
    distributions: &[PiecewiseDensityRatioDistribution],
    target_schema: &[(String, LogicalDType)],
    labels: &HashMap<String, Vec<String>>,
) -> Result<PTFrame, PredictError> {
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
                        mean.get(column_name)
                            .and_then(|values| values.first())
                            .copied()
                            .unwrap_or(f64::NAN)
                    })
                    .collect();
                columns.push((
                    original_target_name(column_name),
                    Arc::new(Float64Array::from(values)) as ArrayRef,
                ));
            }
            LogicalDType::Categorical => {
                let domain = labels.get(column_name).ok_or_else(|| {
                    PredictError::InvalidInput(format!(
                        "missing fitted labels for categorical target '{column_name}'"
                    ))
                })?;
                let values: Vec<String> = categorical
                    .iter()
                    .map(|probabilities| {
                        probabilities
                            .get(column_name)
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
                columns.push((
                    original_target_name(column_name),
                    Arc::new(StringArray::from(values)) as ArrayRef,
                ));
            }
        }
    }
    PTFrame::from_columns(columns).map_err(PredictError::InvalidInput)
}

pub(crate) fn unknown_target_categories(
    frame: &PTFrame,
    dataset: &dyn crate::DatasetView,
) -> Vec<bool> {
    let n = frame.batch().num_rows();
    let mut unknown = vec![false; n];
    for column in dataset
        .target_columns()
        .into_iter()
        .filter(|c| c.logical_dtype() == LogicalDType::Categorical)
    {
        let array = frame
            .batch()
            .column_by_name(column.name())
            .expect("validated target frame");
        let nulls = array.logical_nulls();
        for (i, flag) in unknown.iter_mut().enumerate() {
            *flag |= column.is_null(i) && nulls.as_ref().is_none_or(|n| n.is_valid(i));
        }
    }
    unknown
}
